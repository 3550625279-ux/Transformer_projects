"""
Transformer 语言模型 —— 中文文本生成 (v2)
单文件，融合了权重共享、EMA、梯度累积、Top-p 采样、重复惩罚
"""
import os, re, math, time, json
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import LambdaLR

# ═══════════════════════════ 配置 ═══════════════════════════

CONFIG = {
    # ─── 数据 ───
    "data_path": "天龙八部.txt",
    "data_url": None,
    "max_len": 256,
    "stride": 32,
    "min_freq": 2,
    "max_vocab_size": 5000,
    "val_split": 0.01,                     # 只留 1% 做验证, 99% 训练
    # ─── 模型 ───
    "embed_dim": 256,
    "nhead": 4,
    "num_layers": 4,
    "dropout": 0.2,
    "tie_weights": True,
    # ─── 训练 ───
    "batch_size": 64,
    "accum_steps": 4,                       # 有效 batch = 64*4 = 256
    "lr": 2e-3,                             # 实际峰值的 AdamW LR
    "warmup_steps": 2000,
    "epochs": 40,
    "weight_decay": 0.05,
    "label_smoothing": 0.1,
    "grad_clip": 1.0,
    "ema_decay": 0.999,                     # EMA 衰减
    "patience": 10,
    "device": torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    # ─── 生成 ───
    "top_k": 30,
    "top_p": 0.9,
    "temperature": 0.8,
    "rep_penalty": 1.1,
}

DEVICE = CONFIG["device"]
print(f"🔧 设备: {DEVICE}")

# ═══════════════════════════ 数据 ═══════════════════════════

class Vocab:
    SPECIALS = {"<pad>": 0, "<unk>": 1, "<sos>": 2, "<eos>": 3}

    def __init__(self, texts, min_freq=1, max_vocab_size=10000):
        self.token_to_idx = dict(self.SPECIALS)
        self.idx_to_token = {v: k for k, v in self.SPECIALS.items()}
        counter = Counter()
        for t in texts:
            counter.update(t)
        for token, freq in counter.most_common(max_vocab_size - len(self.SPECIALS)):
            if freq >= min_freq and token not in self.token_to_idx:
                idx = len(self.token_to_idx)
                self.token_to_idx[token] = idx
                self.idx_to_token[idx] = token
        print(f"  词表: {len(self)} 个 token (min_freq={min_freq})")

    def __len__(self):
        return len(self.token_to_idx)

    def __getitem__(self, key):
        return self.token_to_idx.get(key, 1) if isinstance(key, str) else [self.token_to_idx.get(k, 1) for k in key]

    def get(self, key, default=None):
        return self.token_to_idx.get(key, default)

    def encode(self, text):
        return [self.token_to_idx.get(c, 1) for c in text]

    def decode(self, ids):
        return "".join(self.idx_to_token.get(i, "<unk>") for i in ids)


class TextDataset(Dataset):
    """全文滑动窗口"""
    def __init__(self, text, vocab, max_len, stride):
        tokens = [vocab["<sos>"]] + vocab.encode(text) + [vocab["<eos>"]]
        starts = range(0, len(tokens) - max_len, stride)
        self.samples = [tokens[s:s + max_len] for s in starts] if starts else [tokens[:max_len]]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return torch.tensor(self.samples[idx], dtype=torch.long)


def load_and_clean(path, url=None):
    """加载 + 轻度清洗"""
    if not os.path.exists(path):
        if url is None:
            print(f"❌ 文件不存在: {path}")
            return ""
        print(f"⬇️ 下载: {url}")
        import requests
        try:
            r = requests.get(url, timeout=10)
            r.raise_for_status()
            with open(path, "w", encoding="utf-8") as f:
                f.write(r.text)
        except Exception as e:
            print(f"❌ 下载失败: {e}")
            return ""
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()

    lines = raw.split("\n")
    # 跳过首尾的目录/版权行
    head, tail = 0, 0
    for line in lines[:30]:
        if re.search(r"(目录|版权|ISBN|序言|前言|作者简介|电子书|www\.)", line, re.I):
            head += 1
        else:
            break
    for line in reversed(lines):
        if re.search(r"(版权|ISBN|www\.|欢迎)", line, re.I):
            tail += 1
        else:
            break
    lines = lines[head:] if tail == 0 else lines[head:-tail]
    text = "".join(line.strip() for line in lines if line.strip())
    text = re.sub(r"[^一-鿿　-〿＀-￯，。！？；：《》、…—·\"\'\-\n]", "", text)
    print(f"📖 原始 {len(raw):,} 字 → 清洗后 {len(text):,} 字 (保留 {len(text)/len(raw)*100:.1f}%)")
    return text


# ═══════════════════════════ 模型 ═══════════════════════════

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_k = d_model // num_heads
        self.num_heads = num_heads
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        B, L, D = x.shape
        H = self.num_heads
        q = self.wq(x).view(B, L, H, self.d_k).transpose(1, 2)
        k = self.wk(x).view(B, L, H, self.d_k).transpose(1, 2)
        v = self.wv(x).view(B, L, H, self.d_k).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(B, L, D)
        return self.wo(out)


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff)
        self.w2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.w2(self.dropout(F.gelu(self.w1(x))))


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=2000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.shape[1]].to(x.device))


class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        x = x + self.dropout(self.attn(self.norm1(x), mask))
        x = x + self.dropout(self.ffn(self.norm2(x)))
        return x


class TransformerLM(nn.Module):
    def __init__(self, vocab_size, d_model=256, num_heads=4, num_layers=4, dropout=0.1, tie_weights=True):
        super().__init__()
        self.d_model = d_model
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos = PositionalEncoding(d_model, dropout=dropout)
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_model * 4, dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

        # 初始化
        nn.init.normal_(self.embed.weight, std=0.02)
        nn.init.normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

        # ✅ 权重共享 (tie weights)
        if tie_weights:
            self.head.weight = self.embed.weight
            print("  🔗 权重共享: embedding ↔ output layer")

    def causal_mask(self, L):
        return torch.triu(torch.ones(L, L, dtype=torch.bool, device=next(self.parameters()).device), diagonal=1)

    def forward(self, x):
        L = x.shape[1]
        mask = self.causal_mask(L)
        x = self.embed(x) * math.sqrt(self.d_model)
        x = self.pos(x)
        for block in self.blocks:
            x = block(x, mask)
        x = self.norm(x)
        return self.head(x)


# ═══════════════════════════ EMA ═══════════════════════════

class EMA:
    """指数移动平均 —— 平滑模型参数，推理时使用"""
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}
        self._model_ref = model

    def update(self):
        with torch.no_grad():
            for k, v in self._model_ref.state_dict().items():
                self.shadow[k] = self.decay * self.shadow[k] + (1 - self.decay) * v

    def apply(self):
        self._backup = {k: v.detach().clone() for k, v in self._model_ref.state_dict().items()}
        self._model_ref.load_state_dict(self.shadow)

    def restore(self):
        if hasattr(self, "_backup"):
            self._model_ref.load_state_dict(self._backup)
            del self._backup

    def state_dict(self):
        return {"decay": self.decay, "shadow": self.shadow}

    def load_state_dict(self, sd):
        self.decay = sd["decay"]
        self.shadow = sd["shadow"]


# ═══════════════════════════ 训练 ═══════════════════════════

class Trainer:
    def __init__(self, model, config):
        self.model = model
        self.cfg = config
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config["lr"],
            betas=(0.9, 0.98), eps=1e-9,
            weight_decay=config["weight_decay"],
        )
        total_steps = config["epochs"] * 400  # approx batches per epoch
        self.scheduler = self._cosine_schedule(config["warmup_steps"], total_steps)
        self.criterion = nn.CrossEntropyLoss(
            ignore_index=0, label_smoothing=config["label_smoothing"],
        )
        self.ema = EMA(model, config["ema_decay"])
        self.best_val = float("inf")
        self.patience = 0
        self.history = {"train_loss": [], "val_loss": [], "lr": []}

    def _cosine_schedule(self, warmup, total):
        def fn(step):
            if step < warmup:
                return step / max(1, warmup)
            progress = (step - warmup) / max(1, total - warmup)
            return 0.5 * (1.0 + math.cos(math.pi * progress))
        return LambdaLR(self.optimizer, fn)

    def train_epoch(self, loader):
        self.model.train()
        total_loss, n_batches = 0, 0
        self.optimizer.zero_grad()

        for i, batch in enumerate(loader):
            x = batch.to(DEVICE)
            logits = self.model(x[:, :-1])
            loss = self.criterion(logits.reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1))
            loss = loss / self.cfg["accum_steps"]
            loss.backward()

            if (i + 1) % self.cfg["accum_steps"] == 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg["grad_clip"])
                self.optimizer.step()
                self.scheduler.step()
                self.ema.update()
                self.optimizer.zero_grad()

            total_loss += loss.item() * self.cfg["accum_steps"]
            n_batches += 1

        return total_loss / n_batches

    @torch.no_grad()
    def validate(self, loader):
        self.model.eval()
        total, n = 0, 0
        for batch in loader:
            x = batch.to(DEVICE)
            logits = self.model(x[:, :-1])
            loss = self.criterion(logits.reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1))
            total += loss.item()
            n += 1
        return total / n

    def fit(self, train_loader, val_loader, epochs):
        start = time.time()
        for epoch in range(1, epochs + 1):
            train_loss = self.train_epoch(train_loader)
            val_loss = self.validate(val_loader)

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["lr"].append(self.optimizer.param_groups[0]["lr"])

            val_ppl = math.exp(val_loss)
            elapsed = time.time() - start
            lr = self.optimizer.param_groups[0]["lr"]

            print(f"[{epoch:>2}/{epochs}] train={train_loss:.3f} val={val_loss:.3f} "
                  f"ppl={val_ppl:.1f} lr={lr:.2e} {elapsed:.0f}s")

            # 早停
            if val_loss < self.best_val:
                self.best_val = val_loss
                self.patience = 0
                torch.save(self.model.state_dict(), "model_best.pt")
            else:
                self.patience += 1
                if self.patience >= self.cfg["patience"]:
                    print(f"⏹️ 早停 (patience={self.cfg['patience']})")
                    break

        # 加载最佳模型 + 应用 EMA
        print("📦 加载最佳模型 (含 EMA)...")
        self.model.load_state_dict(torch.load("model_best.pt", map_location=DEVICE))
        self.ema.apply()

        # 保存历史
        with open("history.json", "w") as f:
            json.dump(self.history, f)
        print(f"✅ 训练完成! 最佳 Val PPL: {math.exp(self.best_val):.1f}")


# ═══════════════════════════ 生成 ═══════════════════════════

@torch.no_grad()
def generate(model, vocab, prompt, max_len=80, temperature=0.8, top_k=30, top_p=0.9, rep_penalty=1.1):
    """Top-p (nucleus) + Top-k + 重复惩罚"""
    model.eval()
    ids = [vocab["<sos>"]] + vocab.encode(prompt)
    tokens = torch.tensor([ids], device=DEVICE)
    unk_id = vocab.get("<unk>")

    for _ in range(max_len):
        logits = model(tokens)[0, -1, :] / temperature

        # 屏蔽 <unk>
        if unk_id is not None:
            logits[unk_id] = float("-inf")

        # 重复惩罚
        if rep_penalty > 1.0:
            for tid in set(ids):
                logits[tid] /= rep_penalty

        # Top-k 过滤
        if top_k > 0:
            kth = torch.topk(logits, top_k).values.min()
            logits[logits < kth] = float("-inf")

        # Top-p (nucleus) 过滤
        if top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            cumprobs = F.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
            mask = cumprobs - F.softmax(sorted_logits, dim=-1) >= top_p
            sorted_logits[mask] = float("-inf")
            logits.scatter_(0, sorted_indices, sorted_logits)

        # 采样
        probs = F.softmax(logits, dim=-1)
        if probs.sum() == 0:
            break
        next_id = torch.multinomial(probs, 1).item()
        ids.append(next_id)
        tokens = torch.cat([tokens, torch.tensor([[next_id]], device=DEVICE)], dim=1)
        if next_id == vocab.get("<eos>"):
            break

    skip = {vocab.get("<sos>"), vocab.get("<eos>"), vocab.get("<pad>")}
    return "".join(vocab.idx_to_token.get(i, "") for i in ids if i not in skip)


# ═══════════════════════════ 主流程 ═══════════════════════════

def main():
    print("=" * 56)

    # 1 ── 数据 ──
    text = load_and_clean(CONFIG["data_path"], CONFIG["data_url"])
    if not text:
        return

    vocab = Vocab([text], min_freq=CONFIG["min_freq"], max_vocab_size=CONFIG["max_vocab_size"])

    split = int(len(text) * (1 - CONFIG["val_split"]))
    train_ds = TextDataset(text[:split], vocab, CONFIG["max_len"], CONFIG["stride"])
    val_ds = TextDataset(text[split:], vocab, CONFIG["max_len"], CONFIG["stride"])
    train_loader = DataLoader(train_ds, CONFIG["batch_size"], shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, CONFIG["batch_size"], num_workers=0)
    print(f"📊 训练 {len(train_ds)} 样本 | 验证 {len(val_ds)} 样本 | "
          f"batch={CONFIG['batch_size']} accum={CONFIG['accum_steps']} "
          f"(有效 batch={CONFIG['batch_size']*CONFIG['accum_steps']})")

    # 2 ── 模型 ──
    model = TransformerLM(
        vocab_size=len(vocab),
        d_model=CONFIG["embed_dim"],
        num_heads=CONFIG["nhead"],
        num_layers=CONFIG["num_layers"],
        dropout=CONFIG["dropout"],
        tie_weights=CONFIG["tie_weights"],
    ).to(DEVICE)
    params = sum(p.numel() for p in model.parameters())
    print(f"🧠 参数量: {params:,} ({sum(p.numel() for p in model.parameters() if p.requires_grad):,} 可训练)")

    # 3 ── 训练 ──
    trainer = Trainer(model, CONFIG)
    trainer.fit(train_loader, val_loader, CONFIG["epochs"])

    # 4 ── 生成 ──
    print("=" * 56)
    print("🎯 生成示例 (EMA 模型):")
    for prompt in ["乔峰", "段誉", "虚竹", "阿朱", "扫地僧"]:
        gen = generate(model, vocab, prompt,
                       temperature=CONFIG["temperature"],
                       top_k=CONFIG["top_k"],
                       top_p=CONFIG["top_p"],
                       rep_penalty=CONFIG["rep_penalty"])
        print(f"  [{prompt}] {gen}")

    print("=" * 56)
    print("✨ 完成!")


if __name__ == "__main__":
    main()
