from torch import nn
MODEL_NAME="TinyMLP"
def build_model():
 return nn.Sequential(nn.Flatten(),nn.Linear(784,128),nn.LayerNorm(128,elementwise_affine=False),nn.GELU(approximate="tanh"),nn.Linear(128,10))
