import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR
from model import TransformerDecoderLM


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
                  repetition_penalty=1.0, top_p=None, min_len=0):
    model.eval()
    current_tokens = torch.tensor(start_seq, device=device).unsqueeze(0)
    generated_idx = list(start_seq)
    unk_idx = vocab.get("<unk>", -1)
    eos_id = vocab.get("<eos>", -1)
    steps = 0
    with torch.no_grad():
        for _ in range(max_len):
            logits = model(current_tokens)[:, -1, :]  # (1, vocab)
            # 温度缩放
            logits = logits / temperature
            # 重复惩罚：对已生成 token 的 logits 除以 penalty
            if repetition_penalty != 1.0:
                for tid in set(generated_idx):
                    logits[0, tid] /= repetition_penalty
            # 屏蔽 <unk>
            if unk_idx != -1:
                logits[0, unk_idx] = float("-inf")
            # 未达到最少生成字数前，强制屏蔽 <eos>
            if eos_id != -1 and steps < min_len:
                logits[0, eos_id] = float("-inf")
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
            steps += 1
            if next_idx == eos_id:
                break
    skip = {vocab.get("<sos>"), eos_id, vocab.get("<pad>", -1)}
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
        use_flash=config.get("use_flash_attention", False),
    ).to(config["device"])
    return model


def save_model(model, path="model_state.pt"):
    torch.save(model.state_dict(), path)


def load_model(model, path="model_state.pt"):
    state = torch.load(path, map_location="cpu")
    model.load_state_dict(state)
    return model
