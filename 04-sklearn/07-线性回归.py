
# 线性回归 通过拟合一条直线（或超平面）来描述自变量（输入特征）与因变量（输出目标）之间的关联，并可用于预测或分析变量间的影响关系。
from sklearn.linear_model import LinearRegression

# 1. 准备数据
X = [[5], [8], [10], [12], [15], [3], [7], [9], [14], [6]]

y = [55, 65, 70, 75, 85, 50, 60, 72, 80, 58]
model = LinearRegression()
model.fit(X, y)
print(model.coef_)
print(model.intercept_)
# 模型预测 并
import matplotlib.pyplot as plt
import numpy as np

x_line = np.arange(0, 20,  0.1).reshape(-1, 1)
y_line = model.predict(x_line)

plt.plot(x_line, y_line)

plt.scatter(X, y, c='b')

plt.scatter(11, model.predict([[11]]), c='r')

plt.show()


# 损失函数
from sklearn.metrics import mean_squared_error
