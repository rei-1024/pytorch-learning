import numpy as np
import matplotlib.pyplot as plt

# 数据集
x_data = [1.0, 2.0, 3.0]
y_data = [2.0, 4.0, 6.0]

# 模型：y = wx + b
def forward(x, w, b):
    return x * w + b

# 单个样本的平方误差
def loss(x, y, w, b):
    y_pred = forward(x, w, b)
    return (y_pred - y) ** 2

# 保存每组参数和对应的 MSE
w_list = []
b_list = []
mse_list = []

# 尝试不同的 w 和 b
for w in np.arange(0, 5.5, 0.5):
    for b in np.arange(0, 5.5, 0.5):
        loss_sum = 0

        for x_val, y_val in zip(x_data, y_data):
            loss_sum += loss(x_val, y_val, w, b)

        # 平均平方误差（MSE）
        mse = loss_sum / len(x_data)

        w_list.append(w)
        b_list.append(b)
        mse_list.append(mse)

        print(f"w={w:.1f}, b={b:.1f}, MSE={mse:.2f}")

# 画三维散点图：横轴 w，纵轴 b，高度为 MSE
fig = plt.figure()
ax = fig.add_subplot(projection="3d")

points = ax.scatter(w_list, b_list, mse_list, c=mse_list, cmap="viridis")

ax.set_xlabel("w")
ax.set_ylabel("b")
ax.set_zlabel("MSE")
fig.colorbar(points, ax=ax, label="MSE")

plt.show()