import torch
import torch.nn as nn

out = torch.randn(10)
print(out)
target = torch.randn(10)
#  定义 mae损失
criterion = nn.L1Loss()
loss = criterion(out, target)
print(loss)

# 定义mse 均分误差

criterion = nn.MSELoss()

loss = criterion(out, target)
print(loss)

# 定义 smooth_l1 损失
criterion = nn.SmoothL1Loss()
loss = criterion(out, target)
print(loss)

# 回归任务以上损失函数 优缺点
"""


补充说明：什么是目标检测任务 cv 
- 目标检测（Object Detection）= 目标分类 + 目标定位：不仅要知道图中"有什么"（类别），还要知道"在哪里"（位置）
- 模型输出：每个目标的类别概率 + 边界框（bounding box，通常表示为 x, y, w, h 或 x1, y1, x2, y2 四个坐标值）
- 所以目标检测一般有两个子任务分支：
  1. 分类分支：用交叉熵等分类损失，判断框内物体属于哪一类
  2. 回归分支：用回归损失（如 smooth_l1）衡量"预测框坐标"与"真实框坐标"之间的差异
- 为什么回归分支常用 smooth_l1：
  - 边界框的标注本身存在一定误差（人工标注不精确、遮挡、尺度差异大），
    个别样本的坐标偏差可能很大，可以视为"异常值"
  - smooth_l1 在小误差时用平方（平滑、处处可导、易优化），
    在大误差时退化为线性（不会像 mse 那样把大误差平方放大，对异常标注更鲁棒）
  - 因此它比 mae 收敛更快，又比 mse 更抗异常值，成为目标检测回归分支的经典选择

总结：
- mae：对异常值鲁棒性强，不会放大误差，但在 0 点不可导，可能导致后期训练收敛较慢
- mse：处处可导、收敛快，但平方项会放大误差，对异常值敏感
- smooth_l1：小误差时用平方（平滑、易优化），大误差时用线性（鲁棒），综合了两者优点

"""


# 分类问题的损失函数
proba = torch.sigmoid(out)
print(proba)
# 定义真实标签
label = torch.LongTensor([0, 1, 0, 1, 1, 1, 0, 0, 1, 1]).float()
# 计算二元交叉熵
criterion = nn.BCELoss()
loss = criterion(proba, label)
print(loss)

# 方式二 不需要手动sigmod 内置了
criterion = nn.BCEWithLogitsLoss()
loss = criterion(out, label)
print(loss)

# 多分类问题 交叉熵
out = torch.randn(10,6)
print(out)
label = torch.LongTensor([0, 1, 2, 3, 4, 5, 0, 1, 2, 3])
# 内置了 softmax
criterion = nn.CrossEntropyLoss()
loss = criterion(out, label)
print(loss)

#############方式二##############

# 标签改成 独热编码
target_hot = torch.zeros(10, 6)
# 对于位置改成1
# 下面这一行把一维标签 label 转成独热编码（one-hot），分两步理解：
#
# 1) label.view(-1, 1)  —— 变形/重塑（reshape）
#    - label 原本是一维张量，形状 (10,)
#    - view(-1, 1) 表示：把张量重新看成 2 维，列数固定为 1，行数 -1 交由程序自动推断
#      10 个元素 / 每行 1 个 = 10 行，于是形状变成 (10, 1)
#    - 这里的目的是给下面 scatter 提供"索引矩阵"：第 i 行存放的正是第 i 个样本
#      应当被置为 1 的那一列的下标
#
# 2) target_hot.scatter_(dim, index, value)  —— 散射/按索引赋值
#    - 作用：沿维度 dim，用 index 指定位置，把 value（或源张量的值）写进去
#    - dim=1        ：沿第 1 维（列方向）操作
#    - index        ：即 label.view(-1, 1)，告诉它第 i 行要写到第 label[i] 列
#    - value=1      ：写入的数值，这里统一写 1
#    - 末尾下划线 _ ：表示原地（in-place）操作，直接修改 target_hot 本身，
#                      等价于 for i in range(10): target_hot[i][label[i]] = 1
#    - 最终效果：把 label=[0,1,2,3,4,5,0,1,2,3] 变成每行只有一个 1 的 6 维独热向量
#target_hot.scatter_(1, label.view(-1, 1), 1)
target_hot[torch.arange(10), label] = 1
print(target_hot)
idx = target_hot.argmax(dim=-1)
print(idx)


