import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class MaskedScaledDotProductAttention(nn.Module):
    def __init__(self, d_k, dropout=0.1, use_flash=False):
        super().__init__()
        self.d_k = d_k
        self.dropout = nn.Dropout(dropout)
        self.use_flash = use_flash

    def forward(self, q, k, v, mask=None, need_weights=False):
        # FlashAttention 路径：训练和生成时使用，速度快但不能返回注意力权重
        if self.use_flash and not need_weights:
            dropout_p = self.dropout.p if self.training else 0.0
            # F.scaled_dot_product_attention 的 attn_mask 语义：True=屏蔽
            # 我们的 mask 也是 True=屏蔽，直接传入即可
            output = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=mask,
                dropout_p=dropout_p,
            )
            return output, None

        # 手写 attention 路径：需要可视化注意力权重时使用
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask, -1e9)
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        output = torch.matmul(attn_weights, v)
        return output, attn_weights


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1, bias=False, use_flash=False):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.W_q = nn.Linear(d_model, d_model, bias=bias)
        self.W_k = nn.Linear(d_model, d_model, bias=bias)
        self.W_v = nn.Linear(d_model, d_model, bias=bias)
        self.W_o = nn.Linear(d_model, d_model, bias=bias)
        self.attention = MaskedScaledDotProductAttention(self.d_k, dropout, use_flash=use_flash)

    def forward(self, x, mask=None, return_attention=False):
        batch_size, seq_len, _ = x.size()

        def transform(linear_layer, tensor):
            return linear_layer(tensor).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)

        q = transform(self.W_q, x)
        k = transform(self.W_k, x)
        v = transform(self.W_v, x)
        attn_out, attn_weights = self.attention(q, k, v, mask, need_weights=return_attention)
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
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1, use_flash=False):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout, use_flash=use_flash)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None, return_attention=False):
        # Pre-LN: 先归一化，再进子层，残差直连
        attn_out, attn_weights = self.self_attn(self.norm1(x), mask, return_attention=return_attention)
        x = x + self.dropout(attn_out)
        x = x + self.dropout(self.ffn(self.norm2(x)))
        if return_attention:
            return x, attn_weights
        return x


class TransformerDecoderLM(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, num_layers, d_ff, dropout=0.1, pe_max_len=1000, use_flash=False):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.embedding.weight, mean=0, std=0.02)
        self.d_model = d_model
        self.pos_encoding = PositionalEncoding(d_model, max_len=pe_max_len, dropout=dropout)
        self.layers = nn.ModuleList([
            TransformerDecoderLayer(d_model, num_heads, d_ff, dropout, use_flash=use_flash) for _ in range(num_layers)
        ])
        self.final_norm=nn.LayerNorm(d_model)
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
            return logits, all_attn  # list of num_layers 张量
        return logits
