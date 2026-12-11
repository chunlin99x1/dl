import torch
import torch.nn as nn
"""

# ResNet50 整体结构 (输入 N,3,224,224):
#   stem   : Conv7x7(s2) + BN + ReLU + MaxPool(s2)  -> (N, 64, 56, 56)
#   layer1 : 3 个 Bottleneck, planes=64             -> (N, 256, 56, 56)
#   layer2 : 4 个 Bottleneck, planes=128, 首块s2    -> (N, 512, 28, 28)
#   layer3 : 6 个 Bottleneck, planes=256, 首块s2    -> (N, 1024, 14, 14)
#   layer4 : 3 个 Bottleneck, planes=512, 首块s2    -> (N, 2048, 7, 7)
#   head   : 全局平均池化 + Flatten + FC            -> (N, 1000)
#   规律: 空间尺寸越来越小(224->7)，通道数越来越多(3->2048)
#   层数: 1(stem卷积) + 16块x3卷积 + 1(fc) = 50 层，这就是"50"的由来


# Bottleneck 结构 (基本块, expansion=4, 输入 x: N, C_in, H, W):
#   x ──────────────────────────────────────────────┐  (identity / shortcut)
#   │                                               │
#   ├─ Conv1x1(C_in   -> planes,  s=1)      + BN + ReLU
#   ├─ Conv3x3(planes -> planes,  s=stride, p=1) + BN + ReLU
#   ├─ Conv1x1(planes -> planes*4, s=1)     + BN   │
#   └────────────────────────────────────────────── + ┘
#   out = ReLU( BN(conv3) + shortcut(x) )
#   设计思路: 先用 1x1 降维(压缩通道) -> 3x3 提特征 -> 1x1 升维(恢复 4 倍通道)，
#             参数量远小于两个 3x3 堆叠，因此可以堆到很深(ResNet50/101/152)
#   downsample: 当 stride != 1 或 C_in != planes*4 时，shortcut 走 Conv1x1(s=stride)+BN
#               把 x 的空间尺寸和通道数对齐，保证可以逐元素相加
#   注意: 第三个 1x1 卷积后不加 ReLU，先做残差相加，再统一做一次 ReLU
#   stride: layer2/3/4 的每层第一个块传 stride=2 做下采样，其余块 stride=1

"""

class Bottleneck(nn.Module):

    expansion =  4 # 控制 最后一个 cov 通道数*4

    def __init__(self, in_planes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1,bias=False) # 不要 padding
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride,padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        # 为什么要 inplace=True ?
        # 1) 省内存: ReLU 是逐元素操作, 原地改写(x <- max(x,0))不需要额外分配一个输出张量,
        #    ResNet 层数深、特征图大, 这一项能省下可观的显存/内存。
        # 2) 安全前提: 这里的输入是 bn3 的输出, 该张量后面不会再被别处用到,
        #    所以原地改掉它不会影响别的计算。
        # 3) 风险: 若某个张量在 inplace 之后还要被使用/参与反向传播, PyTorch 会报
        #    "one of the variables needed for gradient computation has been modified
        #    by an inplace operation"。所以残差相加(out + identity)这类"要用到原值"
        #    的地方, 输入不能被提前 inplace 掉 —— 本模型正是"先相加, 再统一 ReLU"。
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x))) # 不需要参与反向传播了
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        return  self.relu(out)


class ResNet50(nn.Module):

    def __init__(self,  num_classes=1000):
        super().__init__()
        self.in_planes = 64
        self.conv1 = nn.Conv2d(3, self.in_planes, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(self.in_planes)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)


        self.layer1 = self._make_layer(Bottleneck, 64, 3)
        self.layer2 = self._make_layer(Bottleneck, 128, 4, stride=2)
        self.layer3 = self._make_layer(Bottleneck, 256, 6, stride=2)
        self.layer4 = self._make_layer(Bottleneck, 512, 3, stride=2)

        # ================= head (头: 把特征图变成类别分数) =================
        # 自适应池化: 不管输入特征图是7x7还是别的尺寸, 都压成1x1
        # 每个通道取全图平均 => 得到2048维"图像特征向量"(平移不变, 且无参数)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        # 唯一的全连接层: 2048维特征 -> 1000类logits(未归一化分数, 不是概率)
        # 训练直接配 CrossEntropyLoss(内部含softmax); 推理展示时才手动softmax
        self.fc = nn.Linear(512 * Bottleneck.expansion, num_classes)

        # ================= 权重初始化 =================
        # self.modules() 递归遍历所有子模块(含Sequential里的)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                # Kaiming初始化: 按扇出计算方差, 专为ReLU设计,
                # 保证前向/反向传播时信号方差稳定, 深层网络不爆炸不消失
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                # BN 的缩放gamma置1, 平移beta置0 => 初始时BN相当于纯标准化
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)


    def _make_layer(self, block, planes, blocks, stride=1):
        out_channels = planes * block.expansion
        downsample = None # 采样是一个段神经网络层
        if stride != 1 or self.in_planes != out_channels:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_planes, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

        # 首块
        layers = [
            block(self.in_planes, planes, stride, downsample)
        ]
        # 更新 in_planes 为当前 block 的输出通道数 out_channels(= planes * expansion)。
        # 原因: 首块的第三个 1x1 卷积已经把通道从旧的 in_planes 升维到 out_channels，
        #       所以本层剩下的块、以及下一个 layer 的首块，都应以该值作为输入通道。
        # 例如 layer1: 64 -> 256(=64*4); layer2 首块据此判断 in_planes(256) != 128*4 时才不需要
        # layer2 ?
        # downsample，反之则要加 Conv1x1(s=stride)+BN 做通道/尺寸对齐。
        self.in_planes = out_channels
        for _ in range(1, blocks):
            layers.append(block(self.in_planes, planes))
        return nn.Sequential(*layers)


    def forward(self, x):
        # x: (N, 3, 224, 224)  预处理后的图片: ToTensor(0~1) + ImageNet标准化
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))  # -> (N, 64, 56, 56)
        x = self.layer1(x)   # -> (N, 256, 56, 56)   尺寸不变, 通道x4
        x = self.layer2(x)   # -> (N, 512, 28, 28)   尺寸减半, 通道x2
        x = self.layer3(x)   # -> (N, 1024, 14, 14)  尺寸减半, 通道x2
        x = self.layer4(x)   # -> (N, 2048, 7, 7)    尺寸减半, 通道x2
        x = self.avgpool(x)  # -> (N, 2048, 1, 1)    全局平均池化
        x = torch.flatten(x, 1)  # -> (N, 2048)  从dim=1开始展平, 保留batch维
        return self.fc(x)    # -> (N, num_classes)  输出logits


if __name__ == "__main__":
    model = ResNet50()
    x = torch.randn(2, 3, 224, 224)  # 模拟2张224x224的RGB图
    out = model(x)
    print("输出形状:", out.shape)  # torch.Size([2, 1000])

    n_params = sum(p.numel() for p in model.parameters())
    print(f"参数量: {n_params / 1e6:.1f}M")  # 约25.6M, 和官方一致说明写对了

























