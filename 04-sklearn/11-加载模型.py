import joblib
model = joblib.load("digits_logistic_regression_model.pkl")
print("模型已加载")

# 读取数据
from pathlib import Path
import pandas as pd

file_path = Path.cwd() / "data" / "train.csv"
df = pd.read_csv(file_path)
df.drop("label", axis=1, inplace=True)
y_pred = model.predict(df[:10])
# 显示df的前10行数据 画图
import matplotlib.pyplot as plt

plt.subplots(2, 5)
for i in range(10):
    plt.subplot(2, 5, i+1)
    plt.imshow(df.iloc[i].values.reshape(28, 28))
    plt.axis("off")
    plt.title(y_pred[i])
#plt.show()


print(y_pred)




