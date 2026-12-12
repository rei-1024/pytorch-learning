import torch

#第一步：准备数据集
#第二步：设计模型
#第三步：构造损失函数和优化器
#第四步：设计训练循环：梯度清零->反向传播->让优化器更新参数
x_data = torch.tensor([[1.0], [2.0], [3.0]])
y_data = torch.tensor([[2.0], [4.0], [6.0]])

#基本结构
#class MyModel(torch.nn.Module):
   #def __init__(self):
        #super().__init__()
        #self.layer = torch.nn.Linear(1, 1)

   #def forward(self, x):
        #return self.layer(x)

class LinearModel(torch.nn.Module):
  def __init__(self):
    #无脑记这一行super
    super(LinearModel,self).__init__()
    #创建一个线性层并把它保存到当前模型的self.linear里
    #torch.nn.Linear(输入有x个特征，输出有x个数)
    self.linear = torch.nn.Linear(1,1)

  def forward(self,x):
    y_pred = self.linear(x)
    return y_pred
model = LinearModel()

criterion = torch.nn.MSELoss(reduction="sum")
optimizer = torch.optim.SGD(model.parameters(),lr=0.01)

for epoch in range(1000):
  y_pred = model(x_data)
  loss = criterion(y_pred,y_data)
  print(epoch,loss)

  #梯度清零->反向传播->让优化器更新参数
  optimizer.zero_grad()
  loss.backward()
  optimizer.step()

# Output weight and bias
print('w = ', model.linear.weight.item())
print('b = ', model.linear.bias.item())

# Test Model
x_test = torch.Tensor([[4.0]])
y_test = model(x_test)
print('y_pred = ', y_test.data)