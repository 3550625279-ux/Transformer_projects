import math
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F


def plot_loss_curves(train_losses, val_losses, train_ppls=None, val_ppls=None, save_path="loss_curve.png"):
    """绘制训练/验证损失曲线及 PPL"""
    epochs = range(1, len(train_losses) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # 左图: Loss
    ax1.plot(epochs, train_losses, label="Train Loss", marker=".")
    ax1.plot(epochs, val_losses, label="Val Loss", marker=".")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Loss Curve")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 右图: PPL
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
    """获取所有层的注意力权重"""
    model.eval()
    x = input_ids.unsqueeze(0).to(device)
    with torch.no_grad():
        _, all_attn = model(x, return_attention=True)
    # all_attn: list of (batch, heads, seq_len, seq_len), 每个元素对应一层
    return [attn.squeeze(0) for attn in all_attn]


def plot_attention_heatmap(model, prompt, vocab, inv_vocab, device, max_len=30, save_path="attention.png"):
    """生成文本后绘制每层注意力热力图"""
    # 1) 编码 prompt
    start_ids = [vocab["<sos>"]] + vocab.encode(prompt)
    current = torch.tensor([start_ids], device=device)

    # 2) 自回归生成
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

    full_seq = current.squeeze(0)  # (seq_len,)

    # 3) 一次前向获取所有层注意力
    all_attn = get_attention(model, full_seq, device)  # list of (heads, seq_len, seq_len)
    num_layers = len(all_attn)

    # 4) 解码 token
    skip_ids = {vocab.get("<sos>"), vocab.get("<eos>"), vocab.get("<pad>"), -1}
    tokens = [inv_vocab.get(i.item(), "<unk>") for i in full_seq]
    labels = [t if t not in ("<sos>", "<eos>", "<pad>") else "" for t in tokens]
    seq_len = len(labels)

    # 5) 每层一张图，每行4个head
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

    # 6) 返回生成文本
    gen_text = "".join(
        inv_vocab.get(i.item(), "<unk>") for i in full_seq if i.item() not in skip_ids
    )
    return gen_text
