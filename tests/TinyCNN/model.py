from torch import nn
MODEL_NAME="TinyCNN"
class TinyCNN(nn.Module):
 def __init__(self):
  super().__init__();self.conv1=nn.Conv2d(1,6,5);self.act1=nn.LeakyReLU(13/128);self.pool1=nn.AvgPool2d(2)
  self.conv2=nn.Conv2d(6,12,3);self.act2=nn.ReLU();self.pool2=nn.MaxPool2d(2);self.flatten=nn.Flatten();self.fc=nn.Linear(300,10)
 def forward(self,x):return self.fc(self.flatten(self.pool2(self.act2(self.conv2(self.pool1(self.act1(self.conv1(x))))))))
def build_model():return TinyCNN()
