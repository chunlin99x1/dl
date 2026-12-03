import numpy as np


class PerceptronStandard:
    def __init__(self, learning_rate=0.01, n_iter=10):
        """
        初始化参数（超参数）
        learning_rate: 学习率（每次调旋钮的幅度）
        n_iter: 迭代次数（把整批数据看几遍）
        """
        self.learning_rate = learning_rate
        self.n_iter = n_iter
        self.w = None  # 权重（机器要学的参数）
        self.b = 0.0  # 偏置（机器要学的参数）

    def fit(self, X, y):
        """
        训练模型：机器自己寻找最佳的 w 和 b
        X: 特征矩阵，形状为 (样本数, 特征数)
        y: 真实标签，形状为 (样本数,)，取值 0 或 1
        """
        n_samples, n_features = X.shape

        # 1. 初始化：先瞎猜，把权重全设为 0
        self.w = np.zeros(n_features)
        self.b = 0.0

        # 2. 开始迭代训练（把数据反复看 n_iter 遍）
        for _ in range(self.n_iter):
            for i in range(n_samples):
                # 计算线性输出：z = w·x + b
                linear_output = np.dot(X[i], self.w) + self.b

                # 阶跃函数激活：大于 0 输出 1，否则输出 0
                y_pred = 1 if linear_output > 0 else 0

                # 3. 核心：感知机学习规则（误差驱动更新）
                # 计算误差：(真实值 - 预测值)
                # 如果预测对了，误差为 0，不更新；如果预测错了，才更新！
                update = self.learning_rate * (y[i] - y_pred)

                # 调整旋钮（更新权重和偏置）
                self.w += update * X[i]
                self.b += update

    def predict(self, X):
        """
        预测新数据
        """
        # 批量计算线性输出（向量化，速度极快）
        linear_outputs = np.dot(X, self.w) + self.b

        # 批量应用阶跃函数
        # np.where 相当于批量版的 if-else
        return np.where(linear_outputs > 0, 1, 0)


# ================= 测试一下 =================
if __name__ == '__main__':
    # 准备“与门”数据 (X 是输入，y 是正确答案)
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([0, 0, 0, 1])

    # 实例化模型
    model = PerceptronStandard(learning_rate=0.1, n_iter=10)

    # 训练模型（机器开始自己找 w 和 b）
    model.fit(X, y)

    # 查看机器学到的参数
    print(f"机器学到的权重 w: {model.w}")
    print(f"机器学到的偏置 b: {model.b}")

    # 预测
    print("预测结果:", model.predict(X))