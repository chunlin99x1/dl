import torch
import torch.nn as nn

input = torch.randn(1, 3, 224, 224)
ad_pool = nn.AdaptiveAvgPool2d((1,1))
output = ad_pool(input)
print(output.shape)