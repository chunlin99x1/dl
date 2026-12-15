"""
序列标注 NER —— 主流方案：BERT + softmax  vs  BERT + CRF（真实快递地址语料）

语料：与 20-快递地址要素解析.py 相同（06-nlp/data/address/，1.5 万条真实中文地址）
模型：bert-base-chinese 编码每个字，两种输出头对比——
  1) BERT + softmax：Linear 逐字分类 + CrossEntropy（各位置独立预测）
  2) BERT + CRF   ：Linear 输出发射分数 + 手写 CRF（学习标签转移约束，
                    如 O 后不能接 I-xxx、B-prov 后更可能接 I-prov），
                    训练用前向算法算配分函数，预测用 Viterbi 解码全局最优路径

运行：uv run 06-nlp/21-BERT地址要素解析.py
"""

import importlib.util
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from transformers import BertModel, BertTokenizerFast

# 复用 20 号文件的数据加载 / BIO 解码 / 要素中文名（文件名含数字和中文，用 importlib 导入）
_spec = importlib.util.spec_from_file_location(
    "addr20", Path(__file__).parent / "20-快递地址要素解析.py")
addr20 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(addr20)
load_conll, build_labels, decode_bio = addr20.load_conll, addr20.build_labels, addr20.decode_bio
TYPE_NAMES, tokenize, DATA_DIR = addr20.TYPE_NAMES, addr20.tokenize, addr20.DATA_DIR

MODEL_NAME = "google-bert/bert-base-chinese"
MAX_LEN = 128
IGNORE_INDEX = -100


# ---------------- 数据集：BERT 子词对齐 ----------------
class BertNerDataset(Dataset):
    """语料的 token（字/数字串）可能被 BERT 切成多个子词，
    标签只打在首个子词上，其余子词与 [CLS]/[SEP] 置 -100 不参与训练/评测"""

    def __init__(self, samples, tokenizer, label2id):
        self.items = []
        for tokens, tags in samples:
            enc = tokenizer(tokens, is_split_into_words=True,
                            truncation=True, max_length=MAX_LEN)
            word_ids = enc.word_ids()
            labels, prev = [], None
            for wid in word_ids:
                if wid is None:
                    labels.append(IGNORE_INDEX)          # 特殊 token
                elif wid != prev:
                    labels.append(label2id[tags[wid]])   # 词的第一个子词
                else:
                    labels.append(IGNORE_INDEX)          # 后续子词
                prev = wid
            self.items.append((enc["input_ids"], labels))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


def make_collate(pad_id):
    def collate_fn(batch):
        lengths = torch.tensor([len(ids) for ids, _ in batch])
        max_len = lengths.max().item()
        input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
        labels = torch.full((len(batch), max_len), IGNORE_INDEX, dtype=torch.long)
        for i, (ids, lab) in enumerate(batch):
            input_ids[i, :len(ids)] = torch.tensor(ids)
            labels[i, :len(lab)] = torch.tensor(lab)
        attention_mask = (input_ids != pad_id).long()
        return input_ids, attention_mask, labels
    return collate_fn


# ---------------- 手写 CRF（batch_first，带 mask） ----------------
class CRF(nn.Module):
    """线性链 CRF：score(路径) = start[y0] + Σ emit[t,yt] + Σ trans[y(t-1),yt] + end[y_last]
    loss = logZ(所有路径分数之和, 前向算法) - score(金标路径)
    """

    def __init__(self, num_tags):
        super().__init__()
        self.transitions = nn.Parameter(torch.randn(num_tags, num_tags))  # [i,j] = i->j 转移分
        self.start_transitions = nn.Parameter(torch.randn(num_tags))
        self.end_transitions = nn.Parameter(torch.randn(num_tags))

    def _score(self, emissions, tags, mask):
        """金标路径分数，emissions (B,L,C)  tags (B,L)  mask (B,L) bool"""
        score = self.start_transitions[tags[:, 0]] + \
            emissions[:, 0].gather(1, tags[:, :1]).squeeze(1)
        for t in range(1, emissions.size(1)):
            trans = self.transitions[tags[:, t - 1], tags[:, t]]
            emit = emissions[:, t].gather(1, tags[:, t:t + 1]).squeeze(1)
            score = score + (trans + emit) * mask[:, t]
        last_idx = mask.long().sum(1) - 1                       # 每条序列最后一个有效位置
        last_tags = tags.gather(1, last_idx.unsqueeze(1)).squeeze(1)
        return score + self.end_transitions[last_tags]

    def _log_partition(self, emissions, mask):
        """前向算法：alpha[t,j] = logsumexp_i(alpha[t-1,i] + trans[i,j]) + emit[t,j]"""
        alpha = self.start_transitions + emissions[:, 0]        # (B,C)
        for t in range(1, emissions.size(1)):
            nxt = torch.logsumexp(
                alpha.unsqueeze(2) + self.transitions.unsqueeze(0), dim=1) + emissions[:, t]
            alpha = torch.where(mask[:, t].unsqueeze(1), nxt, alpha)  # padding 位置保持不动
        return torch.logsumexp(alpha + self.end_transitions, dim=1)

    def forward(self, emissions, tags, mask):
        """负对数似然 loss（对 batch 取平均）"""
        return (self._log_partition(emissions, mask) - self._score(emissions, tags, mask)).mean()

    @torch.no_grad()
    def decode(self, emissions, mask):
        """Viterbi：逐位置记录最优前驱，回溯得到全局最优标签路径"""
        score = self.start_transitions + emissions[:, 0]
        history = []
        for t in range(1, emissions.size(1)):
            broadcast = score.unsqueeze(2) + self.transitions.unsqueeze(0)  # (B, prev, next)
            best_score, best_prev = broadcast.max(dim=1)                    # (B, next)
            nxt = best_score + emissions[:, t]
            score = torch.where(mask[:, t].unsqueeze(1), nxt, score)
            history.append(best_prev)
        score = score + self.end_transitions
        best_last = score.argmax(dim=1)
        lengths = mask.long().sum(1)
        paths = []
        for b in range(emissions.size(0)):
            tag = best_last[b].item()
            path = [tag]
            for t in range(lengths[b].item() - 2, -1, -1):
                tag = history[t][b, tag].item()
                path.append(tag)
            paths.append(path[::-1])
        return paths


# ---------------- 模型：BERT + 两种输出头 ----------------
class BertNer(nn.Module):
    def __init__(self, num_labels, use_crf=False):
        super().__init__()
        self.bert = BertModel.from_pretrained(MODEL_NAME)
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_labels)
        self.crf = CRF(num_labels) if use_crf else None

    def emissions(self, input_ids, attention_mask):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return self.classifier(self.dropout(out))  # (B,L,C) 每个位置的发射分数/logits

    def loss(self, emissions, labels, attention_mask):
        if self.crf is None:
            return F.cross_entropy(emissions.reshape(-1, emissions.size(-1)),
                                   labels.reshape(-1), ignore_index=IGNORE_INDEX)
        return self.crf(emissions, labels.clamp(min=0), attention_mask.bool())

    def decode(self, emissions, attention_mask):
        """返回每条序列的完整标签路径 (list[list[int]])"""
        if self.crf is not None:
            return self.crf.decode(emissions, attention_mask.bool())
        return emissions.argmax(dim=-1).tolist()


# ---------------- 评测：还原到词级再算实体 F1 ----------------
@torch.no_grad()
def evaluate(model, loader, id2label, device):
    model.eval()
    pred_spans, gold_spans = set(), set()
    sent_idx = 0
    for input_ids, attention_mask, labels in loader:
        emissions = model.emissions(input_ids.to(device), attention_mask.to(device))
        paths = model.decode(emissions, attention_mask.to(device))
        for i, path in enumerate(paths):
            # 只取有金标的位置（= 每个词的首个子词），还原成词级标签序列
            pos = (labels[i] != IGNORE_INDEX).nonzero().flatten().tolist()
            p_tags = [id2label[path[j]] for j in pos]
            g_tags = [id2label[labels[i, j].item()] for j in pos]
            words = input_ids[i, pos].tolist()  # 用 id 代替文本，同一句内可比即可
            pred_spans |= {(sent_idx + i, *e) for e in decode_bio(words, p_tags)}
            gold_spans |= {(sent_idx + i, *e) for e in decode_bio(words, g_tags)}
        sent_idx += len(paths)
    tp = len(pred_spans & gold_spans)
    precision = tp / max(len(pred_spans), 1)
    recall = tp / max(len(gold_spans), 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    return f1


def train_model(name, use_crf, loaders, num_labels, id2label, device, epochs=3):
    train_loader, dev_loader, test_loader = loaders
    model = BertNer(num_labels, use_crf=use_crf).to(device)
    # BERT 主体用小学习率微调，输出头/CRF 用大学习率
    optimizer = torch.optim.AdamW([
        {"params": model.bert.parameters(), "lr": 2e-5},
        {"params": [p for n, p in model.named_parameters() if not n.startswith("bert")],
         "lr": 1e-3},
    ])
    print(f"\n===== 训练 {name} =====")
    best_f1 = 0.0
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        pbar = tqdm(train_loader, desc=f"{name} epoch {epoch}/{epochs}")
        for input_ids, attention_mask, labels in pbar:
            input_ids, attention_mask, labels = (t.to(device) for t in
                                                 (input_ids, attention_mask, labels))
            emissions = model.emissions(input_ids, attention_mask)
            loss = model.loss(emissions, labels, attention_mask)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += loss.item() * input_ids.size(0)
            pbar.set_postfix(loss=f"{loss.item():.3f}")
        f1 = evaluate(model, dev_loader, id2label, device)
        print(f"{name} epoch {epoch}  loss={total_loss / len(train_loader.dataset):.4f}  "
              f"dev_entity_F1={f1:.4f}")
        best_f1 = max(best_f1, f1)
    test_f1 = evaluate(model, test_loader, id2label, device)
    print(f"{name} 最优 dev_F1={best_f1:.4f}  test_entity_F1={test_f1:.4f}")
    return model, test_f1


# ---------------- 预测展示 ----------------
@torch.no_grad()
def predict(model, tokenizer, id2label, text, device):
    tokens = tokenize(text)
    enc = tokenizer(tokens, is_split_into_words=True, return_tensors="pt",
                    truncation=True, max_length=MAX_LEN)
    input_ids, attention_mask = enc["input_ids"].to(device), enc["attention_mask"].to(device)
    emissions = model.emissions(input_ids, attention_mask)
    path = model.decode(emissions, attention_mask)[0]
    # 每个词取首个子词的标签
    word_ids, tags, prev = enc.word_ids(), [], None
    for j, wid in enumerate(word_ids):
        if wid is not None and wid != prev:
            tags.append(id2label[path[j]])
        prev = wid
    print(f"\n输入地址：{text}")
    for tok, tag in zip(tokens, tags):
        mark = " " if tag == "O" else "*"
        print(f"  {mark} {tok:<6} -> {tag}")
    print("  解析结果：", {TYPE_NAMES.get(t, t): v for t, v, _ in decode_bio(tokens, tags)})
    return decode_bio(tokens, tags)


def main():
    torch.manual_seed(42)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"device={device}")

    # 1. 数据（复用 20 号文件的真实语料）
    train_samples = load_conll(DATA_DIR / "train.txt")
    dev_samples = load_conll(DATA_DIR / "dev.txt")
    test_samples = load_conll(DATA_DIR / "test.txt")
    labels = build_labels(train_samples)
    label2id = {l: i for i, l in enumerate(labels)}
    id2label = {i: l for l, i in label2id.items()}
    tokenizer = BertTokenizerFast.from_pretrained(MODEL_NAME)
    collate = make_collate(tokenizer.pad_token_id)
    train_loader = DataLoader(BertNerDataset(train_samples, tokenizer, label2id),
                              batch_size=32, shuffle=True, collate_fn=collate)
    dev_loader = DataLoader(BertNerDataset(dev_samples, tokenizer, label2id),
                            batch_size=64, shuffle=False, collate_fn=collate)
    test_loader = DataLoader(BertNerDataset(test_samples, tokenizer, label2id),
                             batch_size=64, shuffle=False, collate_fn=collate)
    print(f"train={len(train_samples)} dev={len(dev_samples)} test={len(test_samples)} "
          f"标签数={len(labels)}")

    # 2. 两种主流方案分别训练
    loaders = (train_loader, dev_loader, test_loader)
    softmax_model, softmax_f1 = train_model("BERT+softmax", False, loaders,
                                            len(labels), id2label, device)
    crf_model, crf_f1 = train_model("BERT+CRF", True, loaders,
                                    len(labels), id2label, device)
    print(f"\n===== 对比（test 实体级 F1）=====")
    print(f"BERT+softmax: {softmax_f1:.4f}")
    print(f"BERT+CRF   : {crf_f1:.4f}")

    # 3. 预测演示（第 3 条是 BiLSTM 版解析错过的"6号院"）
    demos = [
        "浙江省杭州市余杭区五常街道文一西路969号淘宝城5号楼",
        "广东省深圳市宝安区西部硅谷大厦",
        "北京市朝阳区望京街道阜通东大街6号院3号楼2单元1101室",
    ]
    for text in demos:
        print(f"\n---------- BERT+CRF ----------")
        predict(crf_model, tokenizer, id2label, text, device)


if __name__ == "__main__":
    main()