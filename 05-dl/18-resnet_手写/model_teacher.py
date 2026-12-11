# 手写 ResNet50
# ============================================================================
# ResNet 核心思想: 残差连接 (Residual Connection)
#   普通网络学的是完整映射 H(x)，深层网络容易梯度消失/退化
#   ResNet 改为学"增量" F(x) = H(x) - x，最终输出 H(x) = F(x) + x
#   好处: 反向传播时梯度可以通过 "+x" 这条捷径直接跨层回传，
#         即使 F(x) 的梯度很小，总梯度也不会消失 => 能训练 50/101/152 层
#
# ResNet50 整体结构 (输入 N,3,224,224):
#   stem   : Conv7x7(s2) + BN + ReLU + MaxPool(s2)  -> (N, 64, 56, 56)
#   layer1 : 3 个 Bottleneck, planes=64             -> (N, 256, 56, 56)
#   layer2 : 4 个 Bottleneck, planes=128, 首块s2    -> (N, 512, 28, 28)
#   layer3 : 6 个 Bottleneck, planes=256, 首块s2    -> (N, 1024, 14, 14)
#   layer4 : 3 个 Bottleneck, planes=512, 首块s2    -> (N, 2048, 7, 7)
#   head   : 全局平均池化 + Flatten + FC            -> (N, 1000)
#   规律: 空间尺寸越来越小(224->7)，通道数越来越多(3->2048)
#   层数: 1(stem卷积) + 16块x3卷积 + 1(fc) = 50 层，这就是"50"的由来
# ============================================================================
import torch
import torch.nn as nn


class Bottleneck(nn.Module):
    """三层残差块 (ResNet50/101/152 专用, ResNet18/34 用的是两层 BasicBlock)

    为什么叫 Bottleneck(瓶颈)?
        通道数变化: 256 -> 64 -> 64 -> 256，中间细两头粗，像瓶子
        1x1 先把通道压下来，3x3 在低维上做昂贵的空间卷积，1x1 再升回去
        对比直接两个 3x3(256->256): 计算量大幅下降，精度基本不变

    数据流 (以 layer1 首块为例, 输入 N,64,56,56):
        conv1 1x1: 64  -> 64   (降维/持平)   N,64,56,56
        conv2 3x3: 64  -> 64   (空间卷积)    N,64,56,56
        conv3 1x1: 64  -> 256  (升维x4)      N,256,56,56
        shortcut : 64  -> 256  (1x1对齐)     N,256,56,56
        相加 -> ReLU                          N,256,56,56
    """
    expansion = 4  # 输出通道 = planes * 4; BasicBlock 的 expansion=1

    def __init__(self, in_planes, planes, stride=1, downsample=None):
        """
        参数:
            in_planes : 输入通道数 (上一个块的输出通道)
            planes    : 中间层通道数 (3x3卷积的通道, 输出是它的4倍)
            stride    : 3x3卷积的步幅; =2 时高宽减半(下采样)
            downsample: 捷径分支的对齐模块; None 表示恒等捷径(直接加x)
        """
        super().__init__()
        # ---- 1x1 卷积: 压缩通道 in_planes -> planes ----
        # 1x1卷积不看空间邻域, 只做通道间的线性组合(相当于逐像素的全连接)
        # bias=False: 后面紧跟 BN, BN 自带可学习的平移参数 beta,
        #             conv 的 bias 会被 BN 减均值抵消, 属于冗余参数, 官方也这么写
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)  # 把每通道归一化到均值0方差1, 稳定训练加速收敛

        # ---- 3x3 卷积: 唯一看空间邻域的层, 真正"提取特征"的地方 ----
        # stride=2 时输出高宽减半, ResNet50 的下采样就靠它(而不是池化)
        # padding=1: 3x3核补1圈零, stride=1 时输出尺寸不变
        #            尺寸公式 out = (in + 2*pad - k)//stride + 1
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        # ---- 1x1 卷积: 升维 planes -> planes*4, 和捷径通道对齐 ----
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)

        # inplace=True: 直接在原张量上修改, 省显存(不影响残差, 因为identity已另存)
        self.relu = nn.ReLU(inplace=True)

        # 捷径分支: 主路输出和 x 的形状必须完全一致才能逐元素相加
        #   通道数变了(如64->256) 或 尺寸变了(stride=2) => 需要1x1卷积对齐
        #   都没变 => None, 恒等捷径, 零参数零计算
        self.downsample = downsample

    def forward(self, x):
        identity = x  # 先把输入存下来, 这就是残差里的 "x"

        out = self.relu(self.bn1(self.conv1(x)))   # 1x1 降维 + BN + ReLU
        out = self.relu(self.bn2(self.conv2(out))) # 3x3 空间卷积 + BN + ReLU
        out = self.bn3(self.conv3(out))            # 1x1 升维 + BN
        # 注意: 这里故意不做 ReLU! 必须"先相加, 后激活"
        # 若先 ReLU, F(x) 恒>=0, 残差只能加不能减, 表达能力受限, 也和论文不符

        if self.downsample is not None:
            identity = self.downsample(x)  # 对齐捷径: 1x1conv(stride) + BN

        out = out + identity      # 残差相加: H(x) = F(x) + x, 梯度的"高速公路"
        return self.relu(out)     # 相加之后再激活


class ResNet(nn.Module):
    """通用 ResNet 骨架: 传入不同的 block 和 layers 可拼出 50/101/152
        resnet50 : Bottleneck, [3, 4, 6, 3]   (16块x3卷积+2 = 50层)
        resnet101: Bottleneck, [3, 4, 23, 3]
        resnet152: Bottleneck, [3, 8, 36, 3]
    """

    def __init__(self, block, layers, num_classes=1000):
        """
        参数:
            block      : 残差块类型 (Bottleneck)
            layers     : 4个stage各自的块数, 如 [3,4,6,3]
            num_classes: 分类类别数, ImageNet=1000; 迁移学习时改成自己的类别数
        """
        super().__init__()
        # 成员变量记录"当前通道数", _make_layer 之间靠它衔接
        # stem 输出 64 通道, 所以从 64 开始
        self.in_planes = 64

        # ================= stem (干: 快速缩小尺寸, 提取底层特征) =================
        # 7x7大核 s2: 224->112, 大感受野抓边缘/纹理等底层特征
        # padding=3: (224 + 2*3 - 7)//2 + 1 = 112
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        # 3x3 s2 p1: 112->56; 整个网络只有这一处池化, 后面下采样全靠卷积stride
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # ================= 4 个 stage (残差块堆叠) =================
        # layer1 不传 stride(=1): 尺寸保持56x56, 但通道 64->256 (首块捷径仍需1x1对齐)
        # layer2/3/4 首块 stride=2: 尺寸减半 56->28->14->7, 通道翻倍 256->512->1024->2048
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        # ================= head (头: 把特征图变成类别分数) =================
        # 自适应池化: 不管输入特征图是7x7还是别的尺寸, 都压成1x1
        # 每个通道取全图平均 => 得到2048维"图像特征向量"(平移不变, 且无参数)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        # 唯一的全连接层: 2048维特征 -> 1000类logits(未归一化分数, 不是概率)
        # 训练直接配 CrossEntropyLoss(内部含softmax); 推理展示时才手动softmax
        self.fc = nn.Linear(512 * block.expansion, num_classes)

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

    def _make_layer(self, block, planes, num_blocks, stride=1):
        """搭建一个 stage: num_blocks 个残差块串成 Sequential

        关键: 只有"首块"可能需要下采样和对齐捷径, 后续块全部恒等捷径
        以 layer2 为例 (输入 N,256,56,56):
            首块: stride=2, 捷径1x1(256->512,s2)  -> N,512,28,28
            块2~4: stride=1, 捷径恒等             -> N,512,28,28
        """
        downsample = None
        out_planes = planes * block.expansion  # 本stage的输出通道
        # 两种情况需要给捷径加 1x1 卷积:
        #   1) stride != 1        : 主路尺寸减半了, 捷径也得减半
        #   2) 输入通道 != 输出通道: 如 layer1 首块 64 != 256
        # 注意 layer1 虽然 stride=1, 但 64->256 通道变了, 所以也要对齐!
        if stride != 1 or self.in_planes != out_planes:
            downsample = nn.Sequential(
                # 1x1卷积同时完成"改通道 + 减尺寸", 步幅和主路3x3保持一致
                nn.Conv2d(self.in_planes, out_planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_planes),
            )

        # 首块: 传入 stride 和对齐模块
        layers = [block(self.in_planes, planes, stride, downsample)]
        self.in_planes = out_planes  # 更新当前通道数, 首块之后通道已固定
        # 后续块: stride=1, downsample=None => 恒等捷径(这正是残差最纯粹的形态)
        for _ in range(1, num_blocks):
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


def resnet50(num_classes=1000):
    """工厂函数: [3,4,6,3] 是 ResNet50 的固定配方"""
    return ResNet(Bottleneck, [3, 4, 6, 3], num_classes)


if __name__ == "__main__":
    model = resnet50()
    x = torch.randn(2, 3, 224, 224)  # 模拟2张224x224的RGB图
    out = model(x)
    print("输出形状:", out.shape)  # torch.Size([2, 1000])

    n_params = sum(p.numel() for p in model.parameters())
    print(f"参数量: {n_params / 1e6:.1f}M")  # 约25.6M, 和官方一致说明写对了

