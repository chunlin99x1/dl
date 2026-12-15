"""
序列标注（Sequence Labeling）—— 命名实体识别 NER

复现课件中"快递地址智能识别"案例：
对文本中的每个字打 BIO 标签（B-XXX 实体开始 / I-XXX 实体中间 / O 实体外部），
从而抽取出 省份、城市、区县、详细地址、收件人、电话。

模型：Embedding -> BiLSTM -> Linear（对每个字做 13 分类）
数据：用模板自动合成的快递地址语料（无需下载数据集）
运行：uv run 05-dl/19-序列标注NER.py
"""

import random

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence
from torch.utils.data import Dataset, DataLoader

# ---------------- 标签体系（BIO） ----------------
ENTITY_TYPES = ["PROV", "CITY", "DIST", "ADDR", "NAME", "PHONE"]
TYPE_NAMES = {"PROV": "省份", "CITY": "城市", "DIST": "区县",
              "ADDR": "详细地址", "NAME": "收件人", "PHONE": "电话"}
LABELS = ["O"] + [f"{p}-{t}" for t in ENTITY_TYPES for p in ("B", "I")]
label2id = {l: i for i, l in enumerate(LABELS)}
id2label = {i: l for l, i in label2id.items()}
IGNORE_INDEX = -100  # padding 位置不参与 loss 计算

# ---------------- 合成语料 ----------------
REGIONS = [
    ("广东省", "深圳市", "宝安区"), ("广东省", "广州市", "天河区"),
    ("浙江省", "杭州市", "西湖区"), ("江苏省", "南京市", "鼓楼区"),
    ("四川省", "成都市", "武侯区"), ("湖北省", "武汉市", "洪山区"),
    ("福建省", "厦门市", "思明区"), ("山东省", "青岛市", "市南区"),
]
ADDRS = ["西部硅谷大厦", "幸福里小区", "阳光花园3栋", "科技园南路8号",
         "世纪广场A座", "滨江壹号", "创业大厦12层", "和平路25号"]
NAMES = ["王雷", "李娜", "张伟", "刘洋", "陈静", "杨帆", "赵敏", "周杰", "孙浩", "吴倩"]


def rand_phone():
    return random.choice(["13", "15", "18"]) + "".join(random.choices("0123456789", k=9))


def make_sample():
    """返回 (字符列表, BIO标签列表)，用不同模板保证句式多样性"""
    p, c, d = random.choice(REGIONS)
    a, n, t = random.choice(ADDRS), random.choice(NAMES), rand_phone()
    region = [(p, "PROV"), (c, "CITY"), (d, "DIST"), (a, "ADDR")]
    templates = [
        [("请把快递寄到", None)] + region + [("，收件人", None), (n, "NAME"), ("，电话", None), (t, "PHONE"), ("。", None)],
        [("收货人：", None), (n, "NAME"), ("，手机号：", None), (t, "PHONE"), ("，地址：", None)] + region,
        [(n, "NAME"), (" ", None), (t, "PHONE"), (" ", None)] + region,
        [("麻烦发到", None)] + region + [("，联系人", None), (n, "NAME"), ("，联系方式", None), (t, "PHONE"), ("，谢谢", None)],
    ]
    chars, tags = [], []
    for text, etype in random.choice(templates):
        for i, ch in enumerate(text):
            chars.append(ch)
            tags.append("O" if etype is None else ("B-" if i == 0 else "I-") + etype)
    return chars, tags


# ---------------- 词表与数据集 ----------------
def build_vocab(samples):
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for chars, _ in samples:
        for ch in chars:
            vocab.setdefault(ch, len(vocab))
    return vocab


class NerDataset(Dataset):
    def __init__(self, samples, vocab):
        self.samples = samples
        self.vocab = vocab

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        chars, tags = self.samples[idx]
        ids = [self.vocab.get(ch, 1) for ch in chars]  # 未登录字 -> <UNK>
        labels = [label2id[t] for t in tags]
        return torch.tensor(ids), torch.tensor(labels)


def collate_fn(batch):
    """按 batch 内最大长度 padding：输入补 0，标签补 -100"""
    xs, ys = zip(*batch)
    lengths = torch.tensor([len(x) for x in xs])
    xs = pad_sequence(xs, batch_first=True, padding_value=0)
    ys = pad_sequence(ys, batch_first=True, padding_value=IGNORE_INDEX)
    return xs, ys, lengths


# ---------------- 模型：BiLSTM 序列标注 ----------------
class BiLSTMTagger(nn.Module):
    def __init__(self, vocab_size, num_labels, emb_dim=64, hidden=64):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden * 2, num_labels)  # 双向拼接 -> 每个字 13 分类

    def forward(self, x, lengths):
        emb = self.embedding(x)  # (B, L, emb_dim)
        packed = pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)  # pack 避免 padding 干扰 LSTM
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
        return self.fc(out)  # (B, L, num_labels)


# ---------------- BIO 解码：标签序列 -> 实体 ----------------
def decode_bio(chars, tags):
    entities = []
    cur_type, cur_text = None, ""
    for ch, tag in zip(chars, tags):
        if tag.startswith("B-"):
            if cur_type:
                entities.append((cur_type, cur_text))
            cur_type, cur_text = tag[2:], ch
        elif tag.startswith("I-") and cur_type == tag[2:]:
            cur_text += ch
        else:  # O 或非法的 I-，结束当前实体
            if cur_type:
                entities.append((cur_type, cur_text))
            cur_type, cur_text = None, ""
    if cur_type:
        entities.append((cur_type, cur_text))
    return entities


def predict(model, vocab, text, device, verbose=True):
    chars = list(text)
    ids = torch.tensor([[vocab.get(ch, 1) for ch in chars]]).to(device)
    lengths = torch.tensor([len(chars)])
    with torch.no_grad():
        logits = model(ids, lengths)
    tags = [id2label[i] for i in logits[0].argmax(dim=-1).tolist()]

    if verbose:
        print(f"\n输入文本：{text}")
        print("-" * 40)
        print("逐字标注结果：")
        for ch, tag in zip(chars, tags):
            mark = " " if tag == "O" else "*"
            print(f"  {mark} {ch}  ->  {tag}")
        print("-" * 40)
        print("抽取出的结构化信息（相当于自动填好的表单）：")
        for etype, value in decode_bio(chars, tags):
            print(f"  {TYPE_NAMES[etype]:<6}: {value}")
    return decode_bio(chars, tags)


def main():
    random.seed(42)
    torch.manual_seed(42)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"device = {device}, 标签数 = {len(LABELS)}: {LABELS}")

    # 1. 生成数据：2000 条训练 + 200 条测试
    train_samples = [make_sample() for _ in range(2000)]
    test_samples = [make_sample() for _ in range(200)]
    vocab = build_vocab(train_samples)
    print(f"词表大小 = {len(vocab)}")

    train_loader = DataLoader(NerDataset(train_samples, vocab), batch_size=64,
                              shuffle=True, collate_fn=collate_fn)
    test_loader = DataLoader(NerDataset(test_samples, vocab), batch_size=64,
                             shuffle=False, collate_fn=collate_fn)

    # 2. 模型 / 损失 / 优化器
    model = BiLSTMTagger(len(vocab), len(LABELS)).to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # 3. 训练
    epochs = 8
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for xs, ys, lengths in train_loader:
            xs, ys = xs.to(device), ys.to(device)
            logits = model(xs, lengths)  # (B, L, 13)
            loss = criterion(logits.reshape(-1, len(LABELS)), ys.reshape(-1))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * xs.size(0)
        print(f"epoch {epoch}/{epochs}  train_loss = {total_loss / len(train_samples):.4f}")

    # 4. 测试集逐字准确率（不含 padding）
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for xs, ys, lengths in test_loader:
            preds = model(xs.to(device), lengths).argmax(dim=-1).cpu()
            mask = ys != IGNORE_INDEX
            correct += ((preds == ys) & mask).sum().item()
            total += mask.sum().item()
    print(f"\n测试集逐字标注准确率: {correct / total:.4%}")

    # 5. 预测课件中的例子
    predict(model, vocab, "请把快递寄到广东省深圳市宝安区西部硅谷大厦，收件人王雷，电话13812345678。", device)
    # 换一个没见过的组合，验证泛化
    predict(model, vocab, "收货人：陈静，手机号：15900001111，地址：浙江省杭州市西湖区阳光花园3栋", device)


if __name__ == "__main__":
    main()