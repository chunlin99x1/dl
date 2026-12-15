import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data  import Dataset, DataLoader
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "05-dl" / "data" / "poems_big.txt"  # 全唐诗3955首（download_poems.py 下载，简体）

def load_data():
    # 读取语料文件（按 UTF-8 解码），并把换行符统一成 "\n"：
    # 1) replace("\r\n", "\n") 把 Windows 的 CRLF 换行转成 LF
    # 2) replace("\r", "\n")   把老式 Mac 的 CR 换行转成 LF
    # 这样后续按行切分/统计时不会残留 "\r"，各平台文本格式一致
    text = DATA.read_text("utf-8").replace("\r\n", "\n").replace("\r", "\n")
    lines = [ line for line in text.split("\n") if line.strip() ]
    # 换行也是字符 要让模型学会"诗写完了"
    text = "\n".join(lines) + "\n"
    chars = sorted(set(text))  # ['\n', '、', '。', '㧑', '一', '丁', '七'...
    word_to_index = {c: i for i, c in enumerate(chars)}
    index_to_word = {i: c for c, i in word_to_index.items()}
    # 原文的ids
    text_ids = torch.LongTensor([word_to_index[c] for c in text])
    return text_ids, word_to_index,index_to_word


text_ids, word_to_index,index_to_word = load_data()
#####  定义常量
embed_size = 256   # 词表4905，比小语料时的128加大
hidden_size = 512  # 28万字符，容量翻倍
max_seq_len = 64
epochs = 20
lr  = 1e-3
def get_device():
    # 优先有 gpu 其次 mps 其次 cpu
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")

device = get_device()
batch_size = 64

##### 定义模型

class Net(nn.Module):
    def __init__(self,vocab_size):
        super().__init__()
        # embedding layer
        self.embedding = nn.Embedding(num_embeddings=vocab_size, embedding_dim=embed_size)
        # rnn layer
        self.rnn = nn.RNN(
            input_size=embed_size,
            hidden_size=hidden_size,
            num_layers=1, #  单层RNN先跑通；效果不够可改2层+dropout=0.2
            batch_first=True,
            bidirectional=False # 预测时能不能"看到整句"？ 能 → 可以双向；必须"边看边写、只看前文" → 禁止双向。
        )
        # linear layer
        self.fc = nn.Linear(hidden_size, vocab_size)


    def forward(self,x,h=None):
        embedded = self.embedding(x)
        output, hidden = self.rnn(embedded, h)
        ########## output: 最顶层、每个时间步的隐状态 (batch, seq, hidden) —— 不是概率！  而是隐状态（特征向量)
        ########## h_n:    每一层、最后时间步的隐状态 (num_layers, batch, hidden)
        ########## 概率要等 fc + softmax
        logits = self.fc(output)
        return logits, hidden  # hidden   记忆接力棒



class PoemsDataset(Dataset):
    def __init__(self, ids, seq_len):
        self.ids = ids
        self.seq_len = seq_len
        # 样本数量
        self.num_samples = max(0, len(ids) - seq_len - 1)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        window = self.ids[idx : idx + self.seq_len + 1]  # (seq_len + 1,)
        x = window[:-1]  # (seq_len,)
        y = window[1:]   # (seq_len,)
        return x, y

train_dataset = PoemsDataset(text_ids, max_seq_len)
train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True,
    drop_last=False,
    num_workers=0,
)




def train(model, optimizer, loss_fn, device,vocab_size):
    model.train()
    for epoch in tqdm(range(epochs)):
        total = 0.0
        count = 0
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output, hidden = model(data)
            loss = loss_fn(output.reshape(-1, vocab_size), target.reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # 防梯度爆炸
            optimizer.step()
            total += loss.item()
            count += 1
        tqdm.write(f"epoch {epoch+1:2d}  loss={total / count:.3f}")
    # 保存模型（用绝对路径，避免受运行时工作目录影响；新词表与旧 model.pt 不兼容）
    torch.save(model.state_dict(), HERE / "model_big.pt")
    tqdm.write("模型保存成功")

# 生成古诗（自回归逐字采样，hidden 接力）
@torch.no_grad()
def generate(model, prompt, max_len=80, temperature=0.8, stop_char="\n"):
    """
    prompt      : 起始文字，字符串 "床前明月光" 或字符列表 ["床","前",...] 都可以
    max_len     : 在 prompt 之外**新生成**的字数上限（不是 prompt 的长度上限！）
    temperature : 采样温度，>1 更随机、<1 更保守；<=0 退化为贪心解码
    stop_char   : 生成到该字符就停（"\n" 表示"这首诗写完了"）
    返回        : prompt + 新生成内容拼成的完整文本
    """
    model.eval()

    # ---------- 1) 统一 prompt 为字符列表 ----------
    # 注意：原代码 `list(prompt) if isinstance(prompt, list) else [prompt]` 判断反了：
    #   字符串才需要 list() 拆成字符；列表直接用。而且 [prompt] 会把整串塞成一个元素。
    # 这里顺便过滤掉词表外的字符，避免 word_to_index[c] 抛 KeyError
    chars = [c for c in list(prompt) if c in word_to_index]
    if not chars:
        raise ValueError("prompt 不能为空，且至少包含一个词表中的字符")

    # 注意：原代码用 max_len 去截断 prompt 是错的（max_len 是"还要生成多少字"）。
    # 若 prompt 过长，这里按训练窗口长度裁剪，只保留结尾部分作为上下文
    if len(chars) > max_seq_len:
        chars = chars[-max_seq_len:]

    # ---------- 2) prefill：把 prompt 整体送进 RNN ----------
    input_ids = torch.LongTensor([[word_to_index[c] for c in chars]]).to(device)  # (1, L)
    logits, hidden = model(input_ids)                                              # logits: (1, L, vocab)

    # ---------- 3) 逐字生成 ----------
    generated = list(chars)
    for _ in range(max_len):
        step_logits = logits[:, -1, :]                 # 只看最后一个时间步 (1, vocab)

        if temperature <= 0:                           # 贪心（顺便避免除 0）
            next_id = step_logits.argmax(dim=-1, keepdim=True)   # (1, 1)
        else:
            probs = torch.softmax(step_logits / temperature, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)    # (1, 1)

        next_char = index_to_word[next_id.item()]
        generated.append(next_char)

        if next_char == stop_char:                     # 读到句末换行，停止
            break

        # 只把刚生成的这一个字喂回去，hidden 作为"记忆接力棒"复用，
        # 不必每一步都把整个序列重新算一遍
        logits, hidden = model(next_id, hidden)        # (1, 1, vocab), (num_layers, 1, hidden)

    return "".join(generated)






if __name__ == '__main__':
    vocab_size = len(word_to_index)
    model = Net(vocab_size=vocab_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    train(model, optimizer, loss_fn, device, vocab_size)
    # 训练完成后想直接加载已有模型时，注释上面 train、改用下面两行：
    # model.load_state_dict(torch.load(HERE / "model_big.pt", map_location=device))

    print(generate(model, "千里江山", temperature=1.0))
