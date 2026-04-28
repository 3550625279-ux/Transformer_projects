"""
单文件 Transformer 语言模型 —— 中文文本生成
包含：数据处理、模型定义、训练、可视化、日志
"""
import math
import os
import re
import random
import collections
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import LambdaLR
import matplotlib.pyplot as plt


# ═══════════════════════════ 配置 ═══════════════════════════

CONFIG = {
    # --- 数据 ---
    "train_data_path": "数据/训练总集.txt",
    "test_data_path": "数据/侠客行_测试集.txt",
    "min_freq": 2,
    "max_vocab_size": 12000,
    "max_len": 256,

    # --- 模型 ---
    "embed_dim": 512,
    "nhead": 8,
    "num_layers": 8,
    "dropout": 0.2,
    "pe_max_len": 1000,

    # --- 训练 ---
    "batch_size": 64,
    "lr": 0.001,
    "warmup_steps": 4000,
    "weight_decay": 0.01,
    "epochs": 60,
    "max_norm": 1.0,
    "label_smoothing": 0.1,
    "device": torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    "max_samples": None,

    # --- 生成 ---
    "gen_max_len": 50,
    "gen_temperature": 0.8,
    "gen_repetition_penalty": 1.2,
    "gen_top_p": 0.9,
    "heatmap_max_len": 30,

    # --- 保存 ---
    "model_save_path": "model_state.pt",
}


# ═══════════════════════════ 数据处理 ═══════════════════════════

class Vocab:
    def __init__(self, texts=None, min_freq=1, max_vocab_size=10000):
        self.token_to_idx = {"<pad>": 0, "<unk>": 1, "<sos>": 2, "<eos>": 3}
        self.idx_to_token = {0: "<pad>", 1: "<unk>", 2: "<sos>", 3: "<eos>"}
        counter = collections.Counter()
        for line in texts:
            counter.update(list(line))
        self.token_freqs = counter.most_common(max_vocab_size - 4)
        for token, freq in self.token_freqs:
            if freq >= min_freq and token not in self.token_to_idx:
                idx = len(self.token_to_idx)
                self.token_to_idx[token] = idx
                self.idx_to_token[idx] = token

    def __len__(self):
        return len(self.token_to_idx)

    def __getitem__(self, tokens):
        if isinstance(tokens, (list, tuple)):
            return [self.token_to_idx.get(t, self.token_to_idx["<unk>"]) for t in tokens]
        return self.token_to_idx.get(tokens, self.token_to_idx["<unk>"])

    def get(self, key, default=None):
        return self.token_to_idx.get(key, default)

    def encode(self, text):
        return [self.token_to_idx.get(c, self.token_to_idx["<unk>"]) for c in text]

    def decode(self, indices):
        return "".join(self.idx_to_token.get(i, "<unk>") for i in indices)


class TextDataSet(Dataset):
    """接收句子列表，从前往后合并成 ≤max_len 的样本"""
    def __init__(self, sentences, vocab, max_len):
        self.vocab = vocab
        self.max_len = max_len
        max_text_len = max_len - 2  # 预留 <sos> 和 <eos>

        # 句子 → 文本样本
        samples_text = []
        buf, buf_len = [], 0
        for sent in sentences:
            n = len(sent)
            if buf_len + n > max_text_len:
                samples_text.append("".join(buf))
                buf, buf_len = [sent], n
            else:
                buf.append(sent)
                buf_len += n
        if buf:
            samples_text.append("".join(buf))

        # 编码
        sos_id, eos_id = vocab["<sos>"], vocab["<eos>"]
        self.samples = []
        for text in samples_text:
            encoded = [sos_id] + vocab.encode(text) + [eos_id]
            self.samples.append(encoded[:max_len])
        self.samples.sort(key=len)  # 按长度排序，方便分桶

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return torch.tensor(self.samples[idx], dtype=torch.long)


def collate_batch(batch):
    """动态填充至 batch 内最大长度"""
    pad_id = 0
    lengths = [len(seq) for seq in batch]
    max_len = max(lengths)
    padded = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    for i, seq in enumerate(batch):
        padded[i, :len(seq)] = seq
    return padded


class SortedBatchSampler:
    """在已排序的 dataset 上分桶，每个 epoch 打乱桶顺序"""
    def __init__(self, dataset, batch_size, shuffle=True):
        n = len(dataset)
        self.batches = [list(range(i, min(i + batch_size, n))) for i in range(0, n, batch_size)]
        self.shuffle = shuffle

    def __iter__(self):
        if self.shuffle:
            random.shuffle(self.batches)
        return iter(self.batches)

    def __len__(self):
        return len(self.batches)


def read_raw_data(file_path):
    """读取文件，返回按空行切分的原始段落列表"""
    if not os.path.exists(file_path):
        print(f"文件不存在: {file_path}")
        return []
    with open(file_path, "r", encoding="utf-8") as f:
        raw_text = f.read()
    paragraphs = re.split(r"\n\s*\n", raw_text)
    print(f"共读取 {len(paragraphs)} 个原始段落（{file_path}）")
    return paragraphs


def clean_to_sentences(paragraphs, max_len=256):
    """过滤无效段落 → 清洗 → 拆成句子（单句 ≤ max_len-2 以预留 <sos>/<eos>）"""
    max_text_len = max_len - 2

    # 过滤 + 清洗段落
    cleaned_paras = []
    for raw_para in paragraphs:
        p = raw_para.replace("\n", "").replace("\r", "").strip()
        if not p or len(p) < 5:
            continue
        if re.match(r"^(?:目录|作者简介|版权信息|谨以此书|返回总目录|电子书|出版|ISBN)", p):
            continue
        p_clean = re.sub(r"[^一-龥a-zA-Z0-9，。！？；：《》、…—·\"\"'‘’（）\-]", "", p).strip()
        if p_clean:
            cleaned_paras.append(p_clean)

    # 拆句子
    sentences = []
    for para in cleaned_paras:
        parts = re.split(r'([。！？])', para)
        for i in range(0, len(parts) - 1, 2):
            sent = (parts[i] + parts[i + 1]).strip()
            if not sent or len(sent) < 2:
                continue
            if len(sent) > max_text_len:
                for start in range(0, len(sent), max_text_len):
                    sentences.append(sent[start:start + max_text_len])
            else:
                sentences.append(sent)
        if len(parts) % 2 == 1:
            last = parts[-1].strip()
            if last:
                if len(last) > max_text_len:
                    for start in range(0, len(last), max_text_len):
                        sentences.append(last[start:start + max_text_len])
                else:
                    sentences.append(last)

    print(f"清洗完成：段落 {len(cleaned_paras)} 个 → 句子 {len(sentences)} 条")
    return sentences


# ═══════════════════════════ 模型定义 ═══════════════════════════

class MaskedScaledDotProductAttention(nn.Module):
    def __init__(self, d_k):
        super().__init__()
        self.d_k = d_k

    def forward(self, q, k, v, mask=None):
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask, -1e9)
        attn_weights = F.softmax(scores, dim=-1)
        output = torch.matmul(attn_weights, v)
        return output, attn_weights


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, bias=False):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.W_q = nn.Linear(d_model, d_model, bias=bias)
        self.W_k = nn.Linear(d_model, d_model, bias=bias)
        self.W_v = nn.Linear(d_model, d_model, bias=bias)
        self.W_o = nn.Linear(d_model, d_model, bias=bias)
        self.attention = MaskedScaledDotProductAttention(self.d_k)

    def forward(self, x, mask=None):
        batch_size, seq_len, _ = x.size()

        def transform(linear_layer, tensor):
            return linear_layer(tensor).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)

        q = transform(self.W_q, x)
        k = transform(self.W_k, x)
        v = transform(self.W_v, x)
        attn_out, attn_weights = self.attention(q, k, v, mask)
        attn_out = attn_out.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        return self.W_o(attn_out), attn_weights


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()

    def forward(self, x):
        return self.w_2(self.dropout(self.activation(self.w_1(x))))


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=1000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        x = x + self.pe[:, : x.shape[1], :].to(x.device)
        return self.dropout(x)


class TransformerDecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None, return_attention=False):
        # Pre-LN
        attn_out, attn_weights = self.self_attn(self.norm1(x), mask)
        x = x + self.dropout(attn_out)
        x = x + self.dropout(self.ffn(self.norm2(x)))
        if return_attention:
            return x, attn_weights
        return x


class TransformerDecoderLM(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, num_layers, d_ff, dropout=0.1, pe_max_len=1000):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.embedding.weight, mean=0, std=0.02)
        self.d_model = d_model
        self.pos_encoding = PositionalEncoding(d_model, max_len=pe_max_len, dropout=dropout)
        self.layers = nn.ModuleList([
            TransformerDecoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.dense = nn.Linear(d_model, vocab_size)
        self.dense.weight = self.embedding.weight  # 权重共享

    def gain_mask(self, seq_len):
        return torch.triu(torch.ones((seq_len, seq_len)), diagonal=1).bool()

    def forward(self, x, return_attention=False):
        seq_size = x.shape[1]
        mask = self.gain_mask(seq_size).to(x.device)
        x = self.embedding(x) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)
        all_attn = []
        for layer in self.layers:
            if return_attention:
                x, attn = layer(x, mask, return_attention=True)
                all_attn.append(attn)
            else:
                x = layer(x, mask)
        x = self.final_norm(x)
        logits = self.dense(x)
        if return_attention:
            return logits, all_attn
        return logits


# ═══════════════════════════ 训练工具 ═══════════════════════════

def get_noam_scheduler(optimizer, warmup_steps=4000):
    """Noam 调度：预热 + 1/sqrt(step) 衰减，峰值为 base_lr"""
    scale = warmup_steps ** 0.5
    def lr_lambda(step):
        step = max(step, 1)
        return min(step ** -0.5, step * warmup_steps ** -1.5) * scale
    return LambdaLR(optimizer, lr_lambda)


def train_epoch(model, train_loader, optimizer, criterion, device, scheduler=None, max_norm=1.0):
    model.train()
    total_loss = 0.0
    for batch in train_loader:
        optimizer.zero_grad()
        src = batch.to(device)
        X = src[:, :-1]
        Y = src[:, 1:]
        Y_hat = model(X)
        l = criterion(Y_hat.reshape(-1, Y_hat.shape[-1]), Y.reshape(-1))
        l.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        total_loss += l.item()
    return total_loss / len(train_loader)


def validate_epoch(model, val_loader, criterion, device, pad_id=0):
    model.eval()
    total_loss = 0.0
    top1_sum = 0
    top5_sum = 0
    valid_sum = 0
    with torch.no_grad():
        for batch in val_loader:
            batch = batch.to(device)
            X, Y = batch[:, :-1], batch[:, 1:]
            logits = model(X)
            loss = criterion(logits.reshape(-1, logits.shape[-1]), Y.reshape(-1))
            total_loss += loss.item()
            # 准确率（屏蔽填充位）
            mask = Y != pad_id
            n_valid = mask.sum().item()
            if n_valid > 0:
                valid_sum += n_valid
                preds = logits.argmax(dim=-1)
                top1_sum += ((preds == Y) & mask).sum().item()
                top5_preds = logits.topk(5, dim=-1).indices
                top5_sum += ((top5_preds == Y.unsqueeze(-1)).any(dim=-1) & mask).sum().item()
    avg_loss = total_loss / len(val_loader)
    metrics = {
        "top1_acc": top1_sum / valid_sum * 100 if valid_sum > 0 else 0.0,
        "top5_acc": top5_sum / valid_sum * 100 if valid_sum > 0 else 0.0,
    }
    return avg_loss, metrics


def generate_text(model, start_seq, vocab, inv_vocab, device, max_len=60, temperature=1.0,
                  repetition_penalty=1.0, top_p=None):
    model.eval()
    current_tokens = torch.tensor(start_seq, device=device).unsqueeze(0)
    generated_idx = list(start_seq)
    unk_idx = vocab.get("<unk>", -1)
    with torch.no_grad():
        for _ in range(max_len):
            logits = model(current_tokens)[:, -1, :]  # (1, vocab)
            # 温度缩放
            logits = logits / temperature
            # 重复惩罚
            if repetition_penalty != 1.0:
                for tid in set(generated_idx):
                    logits[0, tid] /= repetition_penalty
            # 屏蔽 <unk>
            if unk_idx != -1:
                logits[0, unk_idx] = float("-inf")
            # Top-p 过滤
            if top_p is not None and 0 < top_p < 1:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_indices_to_remove = cum_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = False
                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                logits[indices_to_remove] = float("-inf")
            prob = F.softmax(logits, dim=-1)
            next_idx = torch.multinomial(prob, 1).item()
            generated_idx.append(next_idx)
            current_tokens = torch.cat([current_tokens, torch.tensor([[next_idx]], device=device)], dim=1)
            if next_idx == vocab.get("<eos>", -1):
                break
    skip = {vocab.get("<sos>"), vocab.get("<eos>"), vocab.get("<pad>", -1)}
    return "".join(inv_vocab[i] for i in generated_idx if i not in skip)


def build_model(vocab_size, config):
    model = TransformerDecoderLM(
        vocab_size=vocab_size,
        d_model=config["embed_dim"],
        num_heads=config["nhead"],
        num_layers=config["num_layers"],
        d_ff=config["embed_dim"] * 4,
        dropout=config.get("dropout", 0.1),
        pe_max_len=config.get("pe_max_len", 1000),
    ).to(config["device"])
    return model


def save_model(model, path="model_state.pt"):
    torch.save(model.state_dict(), path)


def load_model(model, path="model_state.pt"):
    state = torch.load(path, map_location="cpu")
    model.load_state_dict(state)
    return model


def compute_gen_metrics(text):
    """计算生成文本的 n-gram 多样性指标"""
    chars = list(text)
    if len(chars) < 2:
        return {"distinct_1": 0.0, "distinct_2": 0.0, "distinct_3": 0.0}
    metrics = {}
    for n in (1, 2, 3):
        ngrams = [tuple(chars[i:i+n]) for i in range(len(chars)-n+1)]
        metrics[f"distinct_{n}"] = len(set(ngrams)) / len(ngrams) if ngrams else 0.0
    return metrics


# ═══════════════════════════ 可视化 ═══════════════════════════

def plot_loss_curves(train_losses, val_losses, train_ppls=None, val_ppls=None, save_path="loss_curve.png"):
    epochs = range(1, len(train_losses) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(epochs, train_losses, label="Train Loss", marker=".")
    ax1.plot(epochs, val_losses, label="Val Loss", marker=".")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Loss Curve")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    if val_ppls is not None:
        ax2.plot(epochs, val_ppls, label="Val PPL", marker=".", color="C3")
    if train_ppls is not None:
        ax2.plot(epochs, train_ppls, label="Train PPL", marker=".", color="C2")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Perplexity")
    ax2.set_title("Perplexity (lower is better)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"损失曲线已保存: {save_path}")


def get_attention(model, input_ids, device):
    model.eval()
    x = input_ids.unsqueeze(0).to(device)
    with torch.no_grad():
        _, all_attn = model(x, return_attention=True)
    return [attn.squeeze(0) for attn in all_attn]


def plot_attention_heatmap(model, prompt, vocab, inv_vocab, device, max_len=30, save_path="attention.png"):
    start_ids = [vocab["<sos>"]] + vocab.encode(prompt)
    current = torch.tensor([start_ids], device=device)

    model.eval()
    unk_idx = vocab.get("<unk>", -1)
    with torch.no_grad():
        for _ in range(max_len):
            logits = model(current)
            next_logits = logits[:, -1, :]
            if unk_idx != -1:
                next_logits[0, unk_idx] = float("-inf")
            prob = F.softmax(next_logits, dim=-1)
            next_id = torch.multinomial(prob, 1)
            current = torch.cat([current, next_id], dim=1)
            if next_id.item() == vocab.get("<eos>", -1):
                break

    full_seq = current.squeeze(0)
    all_attn = get_attention(model, full_seq, device)
    skip_ids = {vocab.get("<sos>"), vocab.get("<eos>"), vocab.get("<pad>"), -1}
    tokens = [inv_vocab.get(i.item(), "<unk>") for i in full_seq]
    labels = [t if t not in ("<sos>", "<eos>", "<pad>") else "" for t in tokens]
    seq_len = len(labels)

    cols = 4
    for layer_idx, attn in enumerate(all_attn):
        n_heads = attn.shape[0]
        rows = (n_heads + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 5 * rows))
        axes = axes.flatten() if rows * cols > 1 else [axes]
        for i in range(n_heads):
            ax = axes[i]
            data = attn[i].cpu().numpy()
            im = ax.imshow(data, cmap="viridis", aspect="auto")
            ax.set_title(f"Layer {layer_idx} | Head {i}")
            ax.set_xlabel("Key")
            ax.set_ylabel("Query")
            step = max(1, seq_len // 10)
            ax.set_xticks(range(0, seq_len, step))
            ax.set_xticklabels([labels[j] for j in range(0, seq_len, step)], fontsize=6)
            ax.set_yticks(range(0, seq_len, step))
            ax.set_yticklabels([labels[j] for j in range(0, seq_len, step)], fontsize=6)
            fig.colorbar(im, ax=ax, fraction=0.046)
        for i in range(n_heads, len(axes)):
            axes[i].axis("off")
        layer_path = save_path.replace(".png", f"_layer{layer_idx}.png")
        plt.suptitle(f"Self-Attention Heatmaps - Layer {layer_idx}\nPrompt: {prompt}", fontsize=14)
        plt.tight_layout()
        plt.savefig(layer_path, dpi=150)
        plt.close()

    gen_text = "".join(
        inv_vocab.get(i.item(), "<unk>") for i in full_seq if i.item() not in skip_ids
    )
    return gen_text


# ═══════════════════════════ 主流程 ═══════════════════════════

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))

    # 读取训练集和测试集（独立文件）
    train_paragraphs = read_raw_data(os.path.join(base_dir, CONFIG["train_data_path"]))
    val_paragraphs = read_raw_data(os.path.join(base_dir, CONFIG["test_data_path"]))

    if not train_paragraphs or not val_paragraphs:
        print("训练集或测试集为空，程序终止。")
        return

    # 限制训练集段落数量
    max_samples = CONFIG.get("max_samples")
    if max_samples is not None and len(train_paragraphs) > max_samples:
        print(f"限制数据量: {len(train_paragraphs)} → {max_samples} 条")
        train_paragraphs = train_paragraphs[:max_samples]

    # 不打乱段落：保持按小说分块的原始顺序，避免不同小说的句子混入同一个样本
    train_sentences = clean_to_sentences(train_paragraphs, max_len=CONFIG["max_len"])
    val_sentences = clean_to_sentences(val_paragraphs, max_len=CONFIG["max_len"])

    if not train_sentences or not val_sentences:
        print("训练集或验证集为空，程序终止。")
        return

    # 仅在训练集上构建词表
    vocab = Vocab(train_sentences, min_freq=CONFIG["min_freq"], max_vocab_size=CONFIG["max_vocab_size"])

    train_ds = TextDataSet(train_sentences, vocab, max_len=CONFIG["max_len"])
    val_ds = TextDataSet(val_sentences, vocab, max_len=CONFIG["max_len"])
    train_sampler = SortedBatchSampler(train_ds, CONFIG["batch_size"])
    val_sampler = SortedBatchSampler(val_ds, CONFIG["batch_size"], shuffle=False)
    train_loader = DataLoader(train_ds, batch_sampler=train_sampler, collate_fn=collate_batch)
    val_loader = DataLoader(val_ds, batch_sampler=val_sampler, collate_fn=collate_batch)
    print(f"数据就绪：训练集 {len(train_ds)} 条，验证集 {len(val_ds)} 条 | 词表大小: {len(vocab)}")

    # 构建模型
    model = build_model(len(vocab), CONFIG)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"])
    scheduler = get_noam_scheduler(optimizer, CONFIG["warmup_steps"])
    criterion = nn.CrossEntropyLoss(
        ignore_index=vocab["<pad>"],
        label_smoothing=CONFIG.get("label_smoothing", 0.0),
    )

    # 创建日志文件
    log_dir = os.path.join(base_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(log_dir, f"train_log_{timestamp}.txt")
    log_file = open(log_path, "w", encoding="utf-8")
    log_file.write("=" * 60 + "\n")
    log_file.write(f"训练时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    log_file.write("=" * 60 + "\n\n")
    log_file.write("[模型配置]\n")
    for k, v in CONFIG.items():
        log_file.write(f"  {k}: {v}\n")
    log_file.write(f"\n[数据集]\n")
    log_file.write(f"  训练样本: {len(train_ds)} | 验证样本: {len(val_ds)} | 词表大小: {len(vocab)}\n")
    total_params = sum(p.numel() for p in model.parameters())
    log_file.write(f"  模型参数量: {total_params:,}\n\n")
    log_file.flush()

    # 训练循环
    train_losses, val_losses = [], []
    prompt = "次日清晨，二人来到山下，"
    best_val_loss = float("inf")
    patience = 0
    for epoch in range(CONFIG["epochs"]):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, CONFIG["device"], scheduler, max_norm=CONFIG["max_norm"])
        val_loss, val_metrics = validate_epoch(model, val_loader, criterion, CONFIG["device"], pad_id=vocab["<pad>"])
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        train_ppl = math.exp(train_loss)
        val_ppl = math.exp(val_loss)
        log_line = (f"Epoch {epoch+1:3d}/{CONFIG['epochs']} | "
                     f"Train Loss: {train_loss:.4f} (PPL: {train_ppl:.2f}) | "
                     f"Val Loss: {val_loss:.4f} (PPL: {val_ppl:.2f}) | "
                     f"Top-1: {val_metrics['top1_acc']:.1f}% | "
                     f"Top-5: {val_metrics['top5_acc']:.1f}%")
        print(log_line)
        log_file.write(log_line + "\n")
        log_file.flush()

        # 早停检查
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience = 0
            save_model(model, CONFIG["model_save_path"])
        else:
            patience += 1
            if patience >= 3:
                msg = f"验证损失连续 {patience} 轮未改善，提前停止。"
                print(msg)
                log_file.write(msg + "\n")
                break

        if (epoch + 1) % 5 == 0:
            start_seq = [vocab["<sos>"]] + vocab.encode(prompt)
            generated = generate_text(
                model, start_seq, vocab, vocab.idx_to_token,
                CONFIG["device"],
                max_len=CONFIG["gen_max_len"],
                temperature=CONFIG["gen_temperature"],
                repetition_penalty=CONFIG.get("gen_repetition_penalty", 1.0),
                top_p=CONFIG.get("gen_top_p", None),
            )
            gen_metrics = compute_gen_metrics(generated)
            print(f"生成: {prompt} -> {generated}")
            print(f"       Distinct-1: {gen_metrics['distinct_1']:.2f} | "
                  f"Distinct-2: {gen_metrics['distinct_2']:.2f} | "
                  f"Distinct-3: {gen_metrics['distinct_3']:.2f}")
            log_file.write(f"  [Epoch {epoch+1} 生成]\n")
            log_file.write(f"   prompt: {prompt}\n")
            log_file.write(f"   生成  : {generated}\n")
            log_file.write(f"   Distinct-1: {gen_metrics['distinct_1']:.2f} | "
                           f"Distinct-2: {gen_metrics['distinct_2']:.2f} | "
                           f"Distinct-3: {gen_metrics['distinct_3']:.2f}\n\n")
            log_file.flush()

    # 可视化
    val_ppls = [math.exp(v) for v in val_losses]
    train_ppls = [math.exp(t) for t in train_losses]
    plot_loss_curves(train_losses, val_losses, train_ppls, val_ppls)
    gen_text = plot_attention_heatmap(
        model, prompt, vocab, vocab.idx_to_token, CONFIG["device"], max_len=CONFIG["heatmap_max_len"],
    )
    final_metrics = compute_gen_metrics(gen_text)
    print(f"热力图生成文本: {prompt} -> {gen_text}")
    print(f"       Distinct-1: {final_metrics['distinct_1']:.2f} | "
          f"Distinct-2: {final_metrics['distinct_2']:.2f} | "
          f"Distinct-3: {final_metrics['distinct_3']:.2f}")
    log_file.write(f"\n[最终生成（热力图）]\n")
    log_file.write(f"   prompt: {prompt}\n")
    log_file.write(f"   生成  : {gen_text}\n")
    log_file.write(f"   Distinct-1: {final_metrics['distinct_1']:.2f} | "
                   f"Distinct-2: {final_metrics['distinct_2']:.2f} | "
                   f"Distinct-3: {final_metrics['distinct_3']:.2f}\n")
    best_val_ppl = math.exp(min(val_losses))
    log_file.write(f"\n[训练结束] 最佳验证 PPL: {best_val_ppl:.2f}\n")
    log_file.close()
    print(f"\n训练日志已保存至: {log_path}")


if __name__ == "__main__":
    main()
