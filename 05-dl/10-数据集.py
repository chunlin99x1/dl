# 训练的第一步是 随机选择批数据，pytorch 给我们提供了dataset 和 dataloader 帮助我们去读取随机分批数据

# 自定义dataSet

from torch.utils.data import Dataset
import torch

class MyDataset(Dataset):
    def __init__(self,data):
        self.data = data

    def __len__(self):
        # 获取数据集的大小
        return len(self.data)

    def __getitem__(self, idx):
        # 根据索引获取数据
        return self.data[idx]


data =[1,2,3,4,5]
dataset = MyDataset(data)
print(dataset)
print(dataset[1])

#  pytorch 中的神经网络运算都是基于tensor的 因此更常见的是直接基于 Tensor创建的数据集  TensorDataset

from torch.utils.data import TensorDataset
x = torch.randn(10, 4)
y = torch.randn(10, 1)
# 构造dataset
dataset = TensorDataset(x, y)
print(dataset[0])
# 数据加载器 dataloader可以将自定义的dataset封装成可以迭代的批次  并支持批量处理 数据洗牌等功能

from torch.utils.data import DataLoader
loader  = DataLoader(dataset, batch_size=2, shuffle=True)
for batch_x, batch_y in loader:
    print(batch_x, batch_y)



















