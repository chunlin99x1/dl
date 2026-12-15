"""
序列标注 NER —— 真实快递地址语料：中文地址要素解析

语料：NAACL 2019《Neural Chinese Address Parsing》公开的 1.5 万条真实中文地址
     （CCKS2021 地址要素解析比赛的选手也用它做数据增强）
     来源：https://github.com/leodotnet/neural-chinese-address-parsing
     已下载到 06-nlp/data/address/（train 8957 / dev 2985 / test 2985 条）
格式：CoNLL，每行 "token 标签"，空行分句；数字串作为一个 token（如 602 B-roadno）
标签：21 类要素 × B-/I- + O，共 43 个标签（prov/city/district/town/road/poi/houseno...）

模型：Embedding -> BiLSTM -> Linear（对每个 token 做 43 分类）
运行：uv run 06-nlp/20-快递地址要素解析.py
"""

import re
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence
from torch.utils.data import Dataset, DataLoader

DATA_DIR = Path(__file__).parent / "data" / "address"
IGNORE_INDEX = -100  # padding 位置不参与 loss 计算

# 要素类型的中文名（用于展示解析结果）
TYPE_NAMES = {
    "country": "国家", "prov": "省份", "city": "城市", "district": "区县",
    "devzone": "开发区", "town": "乡镇街道", "community": "社区村",
    "road": "道路", "subroad": "子道路", "roadno": "路号", "subroadno": "子路号",
    "poi": "兴趣点", "subpoi": "子兴趣点", "houseno": "楼栋号",
    "cellno": "单元号", "floorno": "楼层号", "roomno": "房间号",
    "person": "人名", "assist": "辅助词", "redundant": "冗余", "otherinfo": "其他",
}


# ---------------- 语料加载（CoNLL -> token序列 + BIO标签序列） ----------------
def load_conll(path):
    samples = []
    tokens, tags = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:  # 空行 = 一句结束
            if tokens:
                samples.append((tokens, tags))
                tokens, tags = [], []
            continue
        tok, tag = line.rsplit(maxsplit=1)
        tokens.append(tok)
        tags.append(tag)
    if tokens:
        samples.append((tokens, tags))
    return samples


def build_vocab(samples):
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for tokens, _ in samples:
        for tok in tokens:
            vocab.setdefault(tok, len(vocab))
    return vocab


def build_labels(samples):
    labels = ["O"]
    seen = {"O"}
    for _, tags in samples:
        for t in tags:
            if t not in seen:
                seen.add(t)
                labels.append(t)
    return labels


class AddressDataset(Dataset):
    def __init__(self, samples, vocab, label2id):
        self.samples = samples
        self.vocab = vocab
        self.label2id = label2id

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        tokens, tags = self.samples[idx]
        ids = [self.vocab.get(tok, 1) for tok in tokens]  # 未登录 token -> <UNK>
        labels = [self.label2id[t] for t in tags]
        return torch.tensor(ids), torch.tensor(labels)


def collate_fn(batch):
    xs, ys = zip(*batch)
    lengths = torch.tensor([len(x) for x in xs])
    xs = pad_sequence(xs, batch_first=True, padding_value=0)
    ys = pad_sequence(ys, batch_first=True, padding_value=IGNORE_INDEX)
    return xs, ys, lengths


# ---------------- 模型：BiLSTM 序列标注 ----------------
class BiLSTMTagger(nn.Module):
    def __init__(self, vocab_size, num_labels, emb_dim=128, hidden=128, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden * 2, num_labels)

    def forward(self, x, lengths):
        emb = self.dropout(self.embedding(x))
        packed = pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
        return self.fc(self.dropout(out))  # (B, L, num_labels)


# ---------------- BIO 解码与评测 ----------------
def decode_bio(tokens, tags):
    """标签序列 -> 实体列表 [(类型, 文本, 起始位置)]"""
    entities = []
    cur_type, cur_toks, start = None, [], 0
    for i, (tok, tag) in enumerate(zip(tokens, tags)):
        if tag.startswith("B-"):
            if cur_type:
                entities.append((cur_type, "".join(map(str, cur_toks)), start))
            cur_type, cur_toks, start = tag[2:], [tok], i
        elif tag.startswith("I-") and cur_type == tag[2:]:
            cur_toks.append(tok)
        else:
            if cur_type:
                entities.append((cur_type, "".join(map(str, cur_toks)), start))
            cur_type, cur_toks = None, []
    if cur_type:
        entities.append((cur_type, "".join(map(str, cur_toks)), start))
    return entities


@torch.no_grad()
def evaluate(model, loader, id2label, device):
    """返回 (token准确率, 实体级 micro-F1)"""
    model.eval()
    correct = total = 0
    pred_spans, gold_spans = set(), set()  # (句idx, 类型, 文本, 起始位置)
    sent_idx = 0
    for xs, ys, lengths in loader:
        preds = model(xs.to(device), lengths).argmax(dim=-1).cpu()
        mask = ys != IGNORE_INDEX
        correct += ((preds == ys) & mask).sum().item()
        total += mask.sum().item()
        for i, length in enumerate(lengths.tolist()):
            p_tags = [id2label[j] for j in preds[i, :length].tolist()]
            g_tags = [id2label[j] for j in ys[i, :length].tolist()]
            toks = xs[i, :length].tolist()  # 用 id 代替文本，同一句内可比即可
            pred_spans |= {(sent_idx + i, *e) for e in decode_bio(toks, p_tags)}
            gold_spans |= {(sent_idx + i, *e) for e in decode_bio(toks, g_tags)}
        sent_idx += len(lengths)
    tp = len(pred_spans & gold_spans)
    precision = tp / max(len(pred_spans), 1)
    recall = tp / max(len(gold_spans), 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    return correct / total, f1


# ---------------- 预测展示 ----------------
def tokenize(text):
    """与语料一致：连续数字/字母作为一个 token，其余逐字"""
    return re.findall(r"[0-9a-zA-Z]+|.", text)


def predict(model, vocab, label2id, id2label, text, device):
    tokens = tokenize(text)
    ids = torch.tensor([[vocab.get(tok, 1) for tok in tokens]]).to(device)
    lengths = torch.tensor([len(tokens)])
    model.eval()
    with torch.no_grad():
        tags = [id2label[i] for i in model(ids, lengths)[0].argmax(dim=-1).tolist()]

    print(f"\n输入地址：{text}")
    print("-" * 46)
    for tok, tag in zip(tokens, tags):
        mark = " " if tag == "O" else "*"
        print(f"  {mark} {tok:<6} -> {tag}")
    print("-" * 46)
    print("地址要素解析结果：")
    for etype, value, _ in decode_bio(tokens, tags):
        print(f"  {TYPE_NAMES.get(etype, etype):<5}: {value}")


def main():
    torch.manual_seed(42)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    # 1. 加载真实语料
    train_samples = load_conll(DATA_DIR / "train.txt")
    dev_samples = load_conll(DATA_DIR / "dev.txt")
    test_samples = load_conll(DATA_DIR / "test.txt")
    vocab = build_vocab(train_samples)
    labels = build_labels(train_samples)
    label2id = {l: i for i, l in enumerate(labels)}
    id2label = {i: l for l, i in label2id.items()}
    print(f"device={device}  train={len(train_samples)} dev={len(dev_samples)} test={len(test_samples)}")
    print(f"词表={len(vocab)}  标签数={len(labels)}")

    train_loader = DataLoader(AddressDataset(train_samples, vocab, label2id), batch_size=64,
                              shuffle=True, collate_fn=collate_fn)
    dev_loader = DataLoader(AddressDataset(dev_samples, vocab, label2id), batch_size=128,
                            shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(AddressDataset(test_samples, vocab, label2id), batch_size=128,
                             shuffle=False, collate_fn=collate_fn)

    # 2. 模型 / 损失 / 优化器
    model = BiLSTMTagger(len(vocab), len(labels)).to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # 3. 训练，每个 epoch 在 dev 上评测，保留最优模型
    epochs = 12
    best_f1, best_state = 0.0, None
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for xs, ys, lengths in train_loader:
            xs, ys = xs.to(device), ys.to(device)
            logits = model(xs, lengths)
            loss = criterion(logits.reshape(-1, len(labels)), ys.reshape(-1))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * xs.size(0)
        acc, f1 = evaluate(model, dev_loader, id2label, device)
        print(f"epoch {epoch:>2}/{epochs}  loss={total_loss / len(train_samples):.4f}  "
              f"dev_acc={acc:.4f}  dev_entity_F1={f1:.4f}")
        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # 4. 用最优模型在 test 上评测
    model.load_state_dict(best_state)
    acc, f1 = evaluate(model, test_loader, id2label, device)
    print(f"\n最优模型 test: token_acc={acc:.4f}  entity_F1={f1:.4f}")

    # 5. 预测演示
    predict(model, vocab, label2id, id2label,
            "浙江省杭州市余杭区五常街道文一西路969号淘宝城5号楼", device)
    predict(model, vocab, label2id, id2label,
            "广东省深圳市宝安区西部硅谷大厦", device)  # 课件例句中的地址部分
    predict(model, vocab, label2id, id2label,
            "北京市朝阳区望京街道阜通东大街6号院3号楼2单元1101室", device)


if __name__ == "__main__":
    main()