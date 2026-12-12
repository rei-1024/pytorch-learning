import torch

x_data = [1.0,2.0,3.0]
y_data = [1.0,2.0,3.0]

#权重初始值
w = torch.Tensor([1.0])
#需要计算梯度时用True
w.requires_grad = True

#f(x) = wx
def forward(x):
  return x * w
 
def loss(x,y):
  y_pred = forward(x)
  return (y_pred - y) ** 2

print("predict(before training)",4,forward(4).item())

#训练100轮
for epoch in range(100):
  for x,y in zip(x_data,y_data):
    #计算出loss
    l = loss(x,y)
    #计算出所有需要的梯度
    l.backward()
    print("\tgrad:",x,y,w.grad.item())
    #更新
    w.data = w.data - 0.01 * w.grad.data
    #要清零
    w.grad.data.zero_()
  print("progress:",epoch,l.item())

print("predict(after training)",4,forward(4).item())
