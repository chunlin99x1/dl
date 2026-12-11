
"""
核心思想是 在训训练过程中随机让部分神经元失活 打破神经元之间的以来，提高模型的泛化能力


"""
import torch
import torch.nn as nn


x = torch.randn(2,3)
print(x)
dropout = nn.Dropout(p=0.1)
x = dropout(x)
print(x)
