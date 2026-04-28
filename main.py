import math
import os
import torch
import torch.nn as nn
from datetime import datetime
from torch.utils.data import DataLoader

from config import CONFIG
from data import Vocab, TextDataSet, read_raw_data, clean_to_sentences, collate_batch, SortedBatchSampler
from train import train_epoch, validate_epoch, generate_text, build_model, save_model, get_noam_scheduler
from visualize import plot_loss_curves, plot_attention_heatmap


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


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))

    # 读取训练集和测试集（独立文件，不再做 90/10 切分）
    train_paragraphs = read_raw_data(os.path.join(base_dir, CONFIG["train_data_path"]))
    val_paragraphs = read_raw_data(os.path.join(base_dir, CONFIG["test_data_path"]))

    if not train_paragraphs:
        print("训练集为空，程序终止。")
        return
    if not val_paragraphs:
        print("测试集为空，程序终止。")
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
    prompt = "次日清晨，二人来到山下，"  # 用于生成示例文本和热力图的提示语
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
