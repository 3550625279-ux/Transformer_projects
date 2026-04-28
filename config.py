import torch

CONFIG = {
    # --- 数据 ---
    "train_data_path": "数据/训练总集.txt",
    "test_data_path": "数据/侠客行_测试集.txt",
    "data_url": None,
    "min_freq": 2,
    "max_vocab_size": 12000,
    "max_len": 512,

    # --- 模型 ---
    "embed_dim": 512,
    "nhead": 8,
    "num_layers": 6,
    "dropout": 0.2,
    "pe_max_len": 1024,
    "use_flash_attention": True,   # True=PyTorch内置FlashAttention, False=手写attention

    # --- 训练 ---
    "batch_size": 64,
    "lr": 0.001,
    "warmup_steps": 2000,
    "weight_decay": 0.01,
    "epochs": 60,
    "max_norm": 1.0,
    "label_smoothing": 0.1,
    "device": torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    "max_samples": None,

    # --- 生成 ---
    "gen_max_len": 5000,
    "gen_min_len": 500,            # 强制生成的最少字数（此之前禁用<eos>）
    "gen_temperature": 0.8,
    "gen_repetition_penalty": 1.2,
    "gen_top_p": 0.9,
    "heatmap_max_len": 30,

    # --- 保存 ---
    "model_save_path": "model_state.pt",
}
