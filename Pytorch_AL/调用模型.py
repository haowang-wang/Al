#教怎么调用模型
from torch import nn
from torch.optim import SGD
from torch.utils.data import Dataset, DataLoader
import time
import matplotlib.pyplot as plt
import torch
from torchsummary import summary

device = 'cuda' if torch.cuda.is_available() else 'cpu'

model = nn.Sequential(
    nn.Linear(2, 8),
    nn.ReLU(),
    nn.Linear(8, 1)
).to(device)

state_dict = torch.load('mymodel.pth')
model.load_state_dict(state_dict)
model.to(device)

val = [[8,9],[10,11],[1.5,2.5]]
val = torch.tensor(val).float()
print(model(val.to(device)))