import torch
print(torch.__version__)
# gpu mac mps
print(torch.cuda.is_available())
print(torch.backends.mps.is_available())

"""
在深度学习中  处理各种类型的数据 要被计算机转换成数字进行运算

所有的数据存储和计算都依赖于一个核心的数据结构 ——张量（Tensor）。它可以理解为是NumPy数组的升级版，
不仅能存储多维数据，还能在GPU上进行加速运算，这是实现深度学习模型训练的基础。

"""
# 创建标量张量
scalar_tensor = torch.tensor(5)
print(scalar_tensor) # 存储 损失值  准确率

scalar_tensor = torch.tensor(3.14)
print(scalar_tensor)
# 张量的维度
print(scalar_tensor.ndim)
# 张量的形状
print(scalar_tensor.shape) # torch.Size([])

#  创建一维张量 也叫向量
vector_tensor = torch.tensor([1, 2, 3, 4, 5])

print(vector_tensor)

print(vector_tensor.ndim) # 1
print(vector_tensor.shape) # torch.Size([5])

# 二维张量 也叫矩阵
matrix_tensor = torch.tensor([[1, 2, 3], [4, 5, 6]])

print(matrix_tensor)
print(matrix_tensor.ndim) # 2
print(matrix_tensor.shape) # torch.Size([2, 3])

# 高维张量 三维以及以上的矩阵
# 单张彩色图像（形状为 [高度, 宽度, 通道数]
tensor_3d = torch.tensor([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]])

print(tensor_3d)
print(tensor_3d.ndim) # 3
print(tensor_3d.shape) # torch.Size([2, 2, 3])

# 四维张量  例如一个包含多张彩色图像的批量数据（形状为 [批量大小, 高度, 宽度, 通道数]
tensor_4d = torch.tensor([[[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]], [[[13, 14, 15], [16, 17, 18]], [[19, 20, 21], [22, 23, 24]]]])

print(tensor_4d)
print(tensor_4d.ndim) # 4
print(tensor_4d.shape) # torch.Size([2, 2, 2, 3])


# 基于numpy 数组创建张量
import numpy as np
numpy_array = np.array([1, 2, 3, 4, 5])
print(torch.from_numpy(numpy_array))
print(torch.tensor(numpy_array))  # 给 torch.tensor() 传入一个 NumPy ndarray 数组
####### 重要 ########
# torch.from_numpy() 和 torch.tensor() 的主要区别在于，torch.from_numpy() 会共享内存，而 torch.tensor() 会复制数据。
####### 重要 ########

# 创建指定形状的张量  用于后续填充数据 初始化模型参数、

t1 = torch.Tensor(2,3,5)
'''
tensor([[[0., 0., 0., 0., 0.],
         [0., 0., 0., 0., 0.],
         [0., 0., 0., 0., 0.]],

        [[0., 0., 0., 0., 0.],
         [0., 0., 0., 0., 0.],
         [0., 0., 0., 0., 0.]]])
'''
print(t1)
print(t1.ndim)
print(t1.shape)

# 张量的数据类型
"""
只要用了大写 torch.Tensor()，就会强制将张量转为 float32 类型，这是大写类的固定规则，
不推荐用这种方式传数据创建张量，极易造成类型混乱。
"""
t1 = torch.Tensor([[1, 2, 3], [4, 5, 6]])
print(t1.dtype) # torch.float32
t2 = torch.tensor([[1.0, 2, 3], [4, 5, 6]])
print(t2.dtype) # torch.float32
t3 = torch.tensor([[1, 2, 3], [4, 5, 6]])
print(t3.dtype) # torch.int64  自动推断张量的类型

# 如果需要创建指定类型的形状张量，推荐使用 torch.zeros() torch.ones() torch.rand() 等函数
t4 = torch.zeros(2,3,5,dtype=torch.int64)
print(t4.dtype)


#torch.LongTensor()  # torch.int64
#torch.FloatTensor()  # torch.float32
#torch.DoubleTensor()  # torch.float64
#torch.ShortTensor()  # torch.int16
#torch.ByteTensor()  # torch.uint8
#torch.BoolTensor()  # torch.bool
#torch.HalfTensor() #  torch.float16

# 我的显卡算力
print(torch.cuda.device_count())




import time

x = torch.rand(4096, 4096)

t0 = time.perf_counter()
for _ in range(10):
    y_cpu = x @ x
cpu_time = time.perf_counter() - t0
print(f"CPU  10次 4096x4096 矩阵乘法: {cpu_time:.4f}s")
device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)
if device.type == "mps":
    x_mps = x.to(device)
    y_mps = x_mps @ x_mps          # 预热一次，MPS 首次执行有编译开销
    torch.mps.synchronize()        # MPS 是异步执行，计时前必须同步
    t0 = time.perf_counter()
    for _ in range(10):
        y_mps = x_mps @ x_mps
    torch.mps.synchronize()
    mps_time = time.perf_counter() - t0
    print(f"MPS  10次 4096x4096 矩阵乘法: {mps_time:.4f}s")
    print(f"加速比: {cpu_time / mps_time:.2f}x")
    print(f"MPS 当前已分配显存: {torch.mps.current_allocated_memory() / 1024**2:.1f} MB")
































