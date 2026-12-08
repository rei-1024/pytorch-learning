import matplotlib.pyplot as plt

# 训练数据：x 是输入，y 是对应的真实值
x_data = [1.0, 2.0, 3.0]
y_data = [2.0, 4.0, 6.0]

# 权重初始值；这个模型暂时没有偏置 b
w = 1.0

# 保存每一轮训练的轮数和损失，用来画图
epoch_list = []
cost_list = []

# 根据当前的 w 预测 y
# 模型公式：y_pred = x * w
def forward(x):
    return x * w

# 计算所有样本的平均平方误差（cost）
def cost(xs, ys):
    total_cost = 0

    # 把输入 x 和真实值 y 配对
    for x, y in zip(xs, ys):
        y_pred = forward(x)                  # 计算预测值
        total_cost += (y_pred - y) ** 2      # 累加平方误差

    return total_cost / len(xs)              # 返回平均误差


# 计算损失对权重 w 的梯度
def gradient(xs, ys):
    grad = 0

    for x, y in zip(xs, ys):
        # 单个样本的梯度公式：2 * x * (x * w - y)
        grad += 2 * x * (x * w - y)

    return grad / len(xs)                    # 返回平均梯度


# 训练前，查看 x=4 时的预测值
print('Predict (before training)', 4, forward(4))

# 训练 100 轮
for epoch in range(100):
    cost_val = cost(x_data, y_data)          # 计算当前损失
    grad_val = gradient(x_data, y_data)      # 计算当前梯度

    # 记录这一轮的 epoch 和 cost
    epoch_list.append(epoch)
    cost_list.append(cost_val)

    # 梯度下降：沿梯度相反的方向更新 w
    # 0.01 是学习率，控制每次更新的幅度
    w -= 0.01 * grad_val

    print('Epoch:', epoch, 'w=', w, 'loss=', cost_val)

# 训练后，查看 x=4 时的预测值
print('Predict (after training)', 4, forward(4))

# 绘制二维图：横坐标是 epoch，纵坐标是 cost
plt.plot(epoch_list, cost_list)
plt.xlabel('Epoch')
plt.ylabel('Cost')
plt.title('Epoch vs Cost')
plt.grid(True)
plt.show()