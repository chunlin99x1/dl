import torch
import torch.nn as nn

# 定义自定义模型
class MyModel(nn.Module):

    def __init__(self):
        super().__init__()
        # 定义模型的层
        self.linear1 = nn.Linear(in_features=3, out_features=4, bias=True)
        self.linear2 = nn.Linear(in_features=4, out_features=4, bias=True)
        self.out = nn.Linear(in_features=4, out_features=2)

    # 定义 forward 方法
    def forward(self, x):
        x = self.linear1(x)
        # 激活函数
        x = torch.tanh(x)
        x = self.linear2(x)
        x = torch.relu(x)
        x = self.out(x)
        # 输出层激活函数
        x = torch.softmax(x, dim=-1)
        return x



x  = torch.randn(10, 3)
model = MyModel()
y = model(x)
print("模型输出",y)
# 形状
print(x.shape)


## 查看模型的参数 和 模型结构
# 查看第一个全连接层的参数
print(model.linear1.weight)
print(model.linear1.bias)

# 遍历模型所有的参数
for name, param in model.named_parameters():
    print(name, param.shape)

for param in model.parameters():
    print(param.shape)


# 查看模型状态字典
state_dict  = model.state_dict()
print(state_dict.keys())

# 可视化模型的结构
from torchsummary import summary
summary(model, input_size=(3,), batch_size=1, device="cpu")
"""
----------------------------------------------------------------
        Layer (type)               Output Shape         Param #
================================================================
            Linear-1                     [1, 4]              16   3* 4  + 4
            Linear-2                     [1, 4]              20   4* 4  + 4
            Linear-3                     [1, 2]              10   4* 2  + 2
================================================================
Total params: 46
Trainable params: 46
Non-trainable params: 0


"""


