import re
import os
import random
import collections
import requests
import torch
from torch.utils.data import Dataset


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


# ==========================================
# 文本数据读取与清洗


def read_raw_data(file_path, url=None):
    """读取文件，返回按空行切分的原始段落列表"""
    if not os.path.exists(file_path):
        if url is None:
            print(f"文件不存在且未提供下载链接: {file_path}")
            return []
        print(f"正在从网络下载原始语料至: {file_path}...")
        try:
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            raw_text = response.text
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(raw_text)
        except Exception as e:
            print(f"下载失败: {e}")
            return []
    else:
        print(f"检测到本地文件，正在读取: {file_path}")
        with open(file_path, "r", encoding="utf-8") as f:
            raw_text = f.read()

    paragraphs = re.split(r"\n\s*\n", raw_text)
    print(f"共读取 {len(paragraphs)} 个原始段落")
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

