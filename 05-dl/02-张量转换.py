import torch
import numpy as np

t1 = torch.tensor([1, 2, 3])
print("初始张量的数据类型是:", t1.dtype) # torch.int64

# type  通用类型转换
t2 = t1.type(torch.float32)
print("转换后的张量数据类型是:", t2.dtype) # torch.float32

# to  支持 dtype device
t3 = t1.to(torch.float32)
print("转换后的张量数据类型是:", t3.dtype) # torch.float32

#  调用类型的方法
t4 = t1.float()

print("转换后的张量数据类型是:", t4.dtype) # torch.float32

# tensor 和 numpy 的ndarray 转化
t5 = torch.tensor([1, 2, 3])
narr = t5.numpy()
print("转换后的 numpy 数组数据类型是:",type(narr)) # float64

# 注意 numpy 数组和 torch 张量共享内存


# 避免内存共享  深拷贝
t6 = t5.numpy().copy()
print("转换后的 numpy 数组数据类型是:",type(t6)) # float64


## numpy ===>  tensor的转换
narr = np.array([1, 2, 3])
t7 = torch.from_numpy(narr) # 内存也是共享的
print("转换后的张量数据类型是:", t7.dtype) # torch.int64

t7 = torch.from_numpy(narr).clone()
print("转换后的张量数据类型是:  内存不共享 ", t7.dtype) # torch.int64



t8 = torch.tensor(narr)
print("转换后的张量数据类型是:", t8.dtype) # torch.int64


# 张量变 标量
t9 = torch.tensor([1.0])
print("转换后的张量数据类型是:", t9.dtype) # torch.float32
print("转换后的张量数据类型是:", t9.item()) # 1.0

# 仅当元素个数总数为1的时候 调用 item() 否则会报 value error


