"""
使用训练好的模型进行文本生成预测
"""
import os
import torch
from config import CONFIG
from data import Vocab, read_raw_data, clean_to_sentences
from train import build_model, generate_text


def load_vocab_from_training_data(config):
    """重新从训练数据构建词表（必须与训练时一致）"""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    train_path = os.path.join(base_dir, config["train_data_path"])

    if not os.path.exists(train_path):
        print(f"找不到训练数据: {train_path}")
        print("词表需要从训练数据重建，请确保训练数据文件存在。")
        return None

    paragraphs = read_raw_data(train_path)
    sentences = clean_to_sentences(paragraphs, max_len=config["max_len"])
    if not sentences:
        print("训练数据为空，无法构建词表。")
        return None

    vocab = Vocab(sentences, min_freq=config["min_freq"],
                  max_vocab_size=config["max_vocab_size"])
    print(f"词表构建完成 | 大小: {len(vocab)}")
    return vocab


def load_trained_model(vocab_size, config, checkpoint_path):
    """加载训练好的模型权重"""
    model = build_model(vocab_size, config)
    state = torch.load(checkpoint_path, map_location=config["device"])
    model.load_state_dict(state)
    print(f"模型权重加载成功 | 参数量: {sum(p.numel() for p in model.parameters()):,}")
    return model


def main():
    # 1. 选择检查点
    base_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = ["model_state.pt", "best_model.pt"]
    checkpoint = None
    for c in candidates:
        p = os.path.join(base_dir, c)
        if os.path.exists(p):
            checkpoint = p
            print(f"发现模型文件: {c}")
            break

    if checkpoint is None:
        print("未找到模型文件（model_state.pt / best_model.pt），请先训练模型。")
        return

    # 2. 构建词表
    vocab = load_vocab_from_training_data(CONFIG)
    if vocab is None:
        return

    # 3. 加载模型
    model = load_trained_model(len(vocab), CONFIG, checkpoint)

    # 4. 交互式生成
    device = CONFIG["device"]
    print(f"\n设备: {device}")
    print("=" * 50)
    print("输入中文开头，模型将续写后续内容。")
    print("输入 exit 或 quit 退出。")
    print("=" * 50)

    while True:
        prompt = input("\n>>> ").strip()
        if not prompt:
            continue
        if prompt.lower() in ("exit", "quit"):
            break

        start_seq = [vocab["<sos>"]] + vocab.encode(prompt)
        generated = generate_text(
            model, start_seq, vocab, vocab.idx_to_token, device,
            max_len=CONFIG["gen_max_len"],
            temperature=CONFIG["gen_temperature"],
            repetition_penalty=CONFIG["gen_repetition_penalty"],
            top_p=CONFIG["gen_top_p"],
            min_len=CONFIG.get("gen_min_len", 0),
        )
        print(f"续写: {generated}")


if __name__ == "__main__":
    main()
