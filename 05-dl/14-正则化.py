# BN层通常放在线性层之后  激活函数前   通过标准化每一批数据的分布 让训练数据更加稳定

import torch
import torch.nn  as nn

x  = torch.randint(0,10,(5,3)).float()
print(x)
bn = nn.BatchNorm1d(3)
x = bn(x)
print(x)

x2  = torch.randn(5,3,6,7)
print(2)
bn = nn.BatchNorm2d(num_features=3) #
x2 = bn(x2)
print(x2)




"""

防止过拟合 提高模型的泛化能力

Batch Normalization会先对数据进行标准化，再对数据进行缩放和平移：

## 顺便对比：各 BN 版本的传参规则

| 层 | 构造参数 | 输入形状 | 你代码里的例子 |
|---|---|---|---|
| `BatchNorm1d(3)` | C=3 | `(N, C)` 或 `(N, C, L)` | `(5, 3)` ✅ 第 6-9 行正确 |
| `BatchNorm2d(3)` | C=3 | `(N, C, H, W)` | 需 4 维，如 `(5, 3, 4, 4)` |
| `BatchNorm3d(3)` | C=3 | `(N, C, D, H, W)` | 视频/3D 数据 |


"""
from  torch import optim

## l2 正则 也叫 权值衰减

model =  nn.Linear(10, 3)

# l2 正则是放在 SGD 中的
optimizer = optim.SGD(model.parameters(), lr=0.01,weight_decay=5e-4)

