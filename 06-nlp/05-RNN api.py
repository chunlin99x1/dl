import torch
import torch.nn as nn

num_layers = 1
input_size = 10
hidden_size = 8
batch_size = 1
model = nn.RNN(
    input_size=input_size, # 每个时间步输入特征的维度（词向量维度）
    hidden_size=hidden_size, # 隐藏层大小
    num_layers=num_layers, # 层数
    bidirectional= True, # 是否双向
)

input = torch.randn(6, batch_size, input_size)
output, hidden = model(input)
print(output, output.shape) # [6, 1, 16]  (seq_len, batch, D × hidden_size)
print(hidden, hidden.shape)  # [1, 32, 8]  (num_layers × D, batch, hidden_size)

# D = num_directions


"""

output, hidden = model(input)
output  最后一层每个时间步的隐藏状态
hidden  每层每方向最后一个时间步的隐藏状态

# 梯度裁剪防爆炸（训练循环中, backward 之后 step 之前）
# nn.utils.clip_grad_norm_(rnn.parameters(), max_norm=1.0)
"""