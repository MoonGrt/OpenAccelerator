from torch import nn
MODEL_NAME="DepthwiseCNN"
class DepthwiseCNN(nn.Module):
 def __init__(self):
  super().__init__();self.conv=nn.Conv2d(1,8,3);self.relu6=nn.ReLU6();self.depthwise=nn.Conv2d(8,8,3,groups=8)
  self.hardswish=nn.Hardswish();self.pool=nn.MaxPool2d(2);self.pointwise=nn.Conv2d(8,16,1);self.identity=nn.Identity()
  self.flatten=nn.Flatten();self.fc=nn.Linear(2304,10)
 def forward(self,x):return self.fc(self.flatten(self.identity(self.pointwise(self.pool(self.hardswish(self.depthwise(self.relu6(self.conv(x)))))))))
def build_model():return DepthwiseCNN()
