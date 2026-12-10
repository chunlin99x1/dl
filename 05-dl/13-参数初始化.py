import torch
import torch.nn as nn

model = nn.Linear(5,2)

# 参数初始化
# nn.init.zeros_(model.weight)
# 要指定要初始化那个参数
# nn.init.zeros_(model.bias)

# 全1初始化
#nn.init.ones_(model.weight)
#秩初始化  权重参数初始化为单位矩阵  即对角线上的元素为1 其他元素为0
#nn.init.eye_(model.weight)

# 正态初始化
#nn.init.normal_(model.weight, mean=0, std=0.01)
# 均匀初始化
#nn.init.uniform_(model.weight, a=0, b=1)

# xavier 初始化
#nn.init.xavier_uniform_(model.weight)
# kaiming初始化
nn.init.kaiming_normal(model.weight)



print(model.state_dict())


"""
合适的初始化 可以缓解 梯度消失 和梯度爆炸问题

"""