import torch
import torch.nn as nn
from torchsummary import summary

x  = torch.randn(10, 3)
# 使用sequential 创建模型
model = nn.Sequential(
    nn.Linear(3, 4),
    nn.ReLU(),
    nn.Linear(4, 4),
    nn.Tanh(),
    nn.Linear(4, 2),
    # softmax
    nn.Softmax(dim=-1)
)

# 调用模型
y = model(x)
print(y)


summary(model, (3,),batch_size= 10,device='cpu')
# 保存模型 (torch.save)
# 方式一：保存整个模型（结构 + 参数），文件较大且依赖类定义，加载时以 pickle 方式反序列化
torch.save(model, 'model.pth')

# 方式二（官方推荐）：只保存参数 state_dict，更轻量、更安全
torch.save(model.state_dict(), 'model_state_dict.pth')

# 加载示例
# 1) 加载整个模型（PyTorch >= 2.6 默认 weights_only=True，需显式指定为 False）
loaded_model = torch.load('model.pth', weights_only=False) # 为啥 weights_only=False

print(loaded_model)
# 2) 加载参数：需先构建结构相同的模型，再 load_state_dict
model.load_state_dict(loaded_model) # 加载已经训练好的参数，模型结构必须相同

