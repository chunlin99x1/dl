# 训练的第一步是 随机选择批数据，pytorch 给我们提供了dataset 和 dataloader 帮助我们去读取随机分批数据

# 自定义dataSet

from torch.utils.data import Dataset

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

#  pytorch 中的神经网络运算都是基于tensor的