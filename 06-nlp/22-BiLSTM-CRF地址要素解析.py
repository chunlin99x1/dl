"""
序列标注 NER —— 传统方式 + CRF：BiLSTM + CRF（真实快递地址语料）

与 21 号文件（BERT+CRF）对照的"传统方案"：不依赖预训练模型，
Embedding 随机初始化，BiLSTM 编码上下文，CRF 学习标签转移约束。

复用：
  20-快递地址要素解析.py  -> 语料加载 / BiLSTM 编码器 / BIO 解码 / 数据集
  21-BERT地址要素解析.py  -> 手写 CRF（前向算法 + Viterbi）

同场对比：BiLSTM+softmax（基线） vs BiLSTM+CRF
运行：uv run 06-nlp/22-BiLSTM-CRF地址要素解析.py
"""

import importlib.util
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

# 复用 20 / 21 号文件（文件名含数字和中文，用 importlib 导入）
def _load_module(filename, name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parent / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


addr20 = _load_module("20-快递地址要素解析.py", "addr20")
addr21 = _load_module("21-BERT地址要素解析.py", "addr21")

load_conll, build_vocab, build_labels = addr20.load_conll, addr20.build_vocab, addr20.build_labels
decode_bio, TYPE_NAMES, tokenize = addr20.decode_bio, addr20.TYPE_NAMES, addr20.tokenize
DATA_DIR, IGNORE_INDEX = addr20.DATA_DIR, addr20.IGNORE_INDEX
CRF = addr21.CRF


# ---------------- 模型：BiLSTM 编码 + 两种输出头 ----------------
class BiLSTMNer(nn.Module):
    def __init__(self, vocab_size, num_labels, use_crf=False):
        super().__init__()
        self.tagger = addr20.BiLSTMTagger(vocab_size, num_labels)  # Embedding->BiLSTM->Linear
        self.crf = CRF(num_labels) if use_crf else None

    def emissions(self, xs, lengths):
        return self.tagger(xs, lengths)  # (B,L,C) 发射分数/logits

    @staticmethod
    def mask_of(lengths, max_len):
        return torch.arange(max_len).unsqueeze(0) < lengths.unsqueeze(1)  # (B,L) bool

    def loss(self, emissions, labels, lengths):
        if self.crf is None:
            return F.cross_entropy(emissions.reshape(-1, emissions.size(-1)),
                                   labels.reshape(-1), ignore_index=IGNORE_INDEX)
        mask = self.mask_of(lengths, emissions.size(1)).to(emissions.device)
        return self.crf(emissions, labels.clamp(min=0), mask)

    def decode(self, emissions, lengths):
        """每条序列的完整标签路径 (list[list[int]])"""
        if self.crf is not None:
            mask = self.mask_of(lengths, emissions.size(1)).to(emissions.device)
            return self.crf.decode(emissions, mask)
        return [emissions[i, :lengths[i]].argmax(dim=-1).tolist()
                for i in range(emissions.size(0))]


# ---------------- 评测：词级实体 micro-F1 ----------------
@torch.no_grad()
def evaluate(model, loader, id2label, device):
    model.eval()
    correct = total = 0
    pred_spans, gold_spans = set(), set()
    sent_idx = 0
    for xs, ys, lengths in loader:
        emissions = model.emissions(xs.to(device), lengths)
        paths = model.decode(emissions, lengths)
        preds = torch.zeros_like(ys)
        for i, path in enumerate(paths):
            preds[i, :len(path)] = torch.tensor(path)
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


def train_model(name, use_crf, loaders, vocab_size, num_labels, id2label, device, epochs=12):
    train_loader, dev_loader, test_loader = loaders
    model = BiLSTMNer(vocab_size, num_labels, use_crf=use_crf).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    print(f"\n===== 训练 {name} =====")
    best_f1, best_state = 0.0, None
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for xs, ys, lengths in train_loader:
            xs, ys = xs.to(device), ys.to(device)
            emissions = model.emissions(xs, lengths)
            loss = model.loss(emissions, ys, lengths)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += loss.item() * xs.size(0)
        acc, f1 = evaluate(model, dev_loader, id2label, device)
        print(f"{name} epoch {epoch:>2}/{epochs}  loss={total_loss / len(train_loader.dataset):.4f}  "
              f"dev_acc={acc:.4f}  dev_entity_F1={f1:.4f}")
        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    acc, f1 = evaluate(model, test_loader, id2label, device)
    print(f"{name} 最优 dev_F1={best_f1:.4f}  test: token_acc={acc:.4f}  entity_F1={f1:.4f}")
    return model, f1


# ---------------- 预测展示 ----------------
@torch.no_grad()
def predict(model, vocab, id2label, text, device):
    tokens = tokenize(text)
    xs = torch.tensor([[vocab.get(tok, 1) for tok in tokens]]).to(device)
    lengths = torch.tensor([len(tokens)])
    model.eval()
    emissions = model.emissions(xs, lengths)
    tags = [id2label[i] for i in model.decode(emissions, lengths)[0]]
    print(f"\n输入地址：{text}")
    for tok, tag in zip(tokens, tags):
        mark = " " if tag == "O" else "*"
        print(f"  {mark} {tok:<6} -> {tag}")
    print("  解析结果：", {TYPE_NAMES.get(t, t): v for t, v, _ in decode_bio(tokens, tags)})


def main():
    torch.manual_seed(42)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"device={device}")

    # 1. 真实语料（与 20/21 号文件相同）
    train_samples = load_conll(DATA_DIR / "train.txt")
    dev_samples = load_conll(DATA_DIR / "dev.txt")
    test_samples = load_conll(DATA_DIR / "test.txt")
    vocab = build_vocab(train_samples)
    labels = build_labels(train_samples)
    label2id = {l: i for i, l in enumerate(labels)}
    id2label = {i: l for l, i in label2id.items()}
    print(f"train={len(train_samples)} dev={len(dev_samples)} test={len(test_samples)} "
          f"词表={len(vocab)} 标签数={len(labels)}")

    train_loader = DataLoader(addr20.AddressDataset(train_samples, vocab, label2id),
                              batch_size=64, shuffle=True, collate_fn=addr20.collate_fn)
    dev_loader = DataLoader(addr20.AddressDataset(dev_samples, vocab, label2id),
                            batch_size=128, shuffle=False, collate_fn=addr20.collate_fn)
    test_loader = DataLoader(addr20.AddressDataset(test_samples, vocab, label2id),
                             batch_size=128, shuffle=False, collate_fn=addr20.collate_fn)

    # 2. 同场对比：softmax 基线 vs CRF
    loaders = (train_loader, dev_loader, test_loader)
    _, softmax_f1 = train_model("BiLSTM+softmax", False, loaders,
                                len(vocab), len(labels), id2label, device)
    crf_model, crf_f1 = train_model("BiLSTM+CRF", True, loaders,
                                    len(vocab), len(labels), id2label, device)
    print(f"\n===== 对比（test 实体级 F1）=====")
    print(f"BiLSTM+softmax: {softmax_f1:.4f}")
    print(f"BiLSTM+CRF   : {crf_f1:.4f}")

    # 3. 预测演示（第 3 条是 softmax 版解析错过的"6号院"）
    demos = [
        "浙江省杭州市余杭区五常街道文一西路969号淘宝城5号楼",
        "广东省深圳市宝安区西部硅谷大厦",
        "北京市朝阳区望京街道阜通东大街6号院3号楼2单元1101室",
    ]
    for text in demos:
        print("\n---------- BiLSTM+CRF ----------")
        predict(crf_model, vocab, id2label, text, device)


if __name__ == "__main__":
    main()