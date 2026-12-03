import torch

# 固定步长生成
t1 =  torch.arange(start=0, end=30, step=2).reshape(1,-1)
print(t1,t1.shape)

# 固定数量线性生成
t2 =  torch.linspace(2,10,7)
print(t2,t2.shape) # 步长会自动计算 # tensor([ 2.0000,  3.3333,  4.6667,  6.0000,  7.3333,  8.6667, 10.0000])

# 对数间隔生成
t3 = torch.logspace(1,8,8)
print(t3,t3.shape)  # 10^1 10^2 ...

# 根据填充创建张量

t1 = torch.ones(3)
print(t1,t1.shape)
t2 = torch.ones_like(t1)
print(t2,t2.shape)
# empty
t3 = torch.empty(3,2)
print(t3,t3.shape) # 内容没初始化  内存中残留的随机值


t4 = torch.rand(3,2)
print(t4,t4.shape)

# full 全部填充
t1 = torch.full((3,2),5) # 全部使用 5 填充
print(t1,t1.shape)

# eye  单位矩阵
t1 = torch.eye(3)
print(t1,t1.shape)
"""
tensor([[1., 0., 0.],
        [0., 1., 0.],
        [0., 0., 1.]]) torch.Size([3, 3])
"""
t2 = torch.eye(5, 6)
print(t2)
print(t2.shape)


### 随机正态分布
t1 = torch.randn(3,2)
print(t1,t1.shape)

# 普通正态分布 均值5 标准差2
t1 = torch.normal(5,2,(3,2))
print(t1,t1.shape)


### randperm  将一个整数序列进行随机打乱
t2 = torch.randperm(20)
print(t2,t2.shape)


# 设置随机种子     固定种子后 每次运行结果都一样
torch.manual_seed(10)

# 查看随机种子
print(torch.initial_seed())


t1 = torch.rand(3,2)
print(t1,t1.shape)
