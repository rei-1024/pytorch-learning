import numpy as np
import matplotlib.pyplot as plt

#数据集
x_data = [1.0,2.0,3.0]
y_data = [2.0,4.0,6.0]

#y = f(x)
def forward(x):
  return x * w + b

#loss函数
def loss(x,y):
  y_pred = forward(x)
  return (y_pred - y) * (y_pred - y)

w_list = []
b_list = []
mse_list = []

for w in np.arange(0,5.5,0.5):
  for b in np.arange(0,5.5,0.5):
    print("w=",w,"b=",b)
    loss_sum = 0
    for x_val,y_val in zip(x_data,y_data):
      #算出y预测值
      y_pred_val = forward(x_val)
      #算出loss值
      loss_val = loss(x_val,y_val)
      #累加loss值
      loss_sum += loss_val
      print("\t",x_val,y_val,y_pred_val,loss_val)
    print("MSE=",loss_sum/3)
    #将结果添加到list方便后续画图
    w_list.append(w)
    b_list.append(b)
    mse_list.append(loss_sum/3)


# 生成数据
x = np.linspace(0, 5, 100)
y = np.linspace(0, 5, 100)
X, Y = np.meshgrid(x, y)
Z = np.sin(np.sqrt(X**2 + Y**2))

# 创建三维图
fig = plt.figure()
ax = fig.add_subplot(111, projection="3d")

ax.plot_surface(X, Y, Z, cmap="viridis")

ax.set_xlabel("w")
ax.set_ylabel("b")
ax.set_zlabel("loss")
plt.show()