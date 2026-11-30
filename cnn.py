import torch
import torch.nn as nn

class DrawingCNN (nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(in_channels= 1, out_channels= 16, kernel_size= 3, padding= 1)
        self.conv2 = nn.Conv2d(in_channels= 16, out_channels= 32, kernel_size=3, padding=1)

        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(kernel_size=2, stride= 2)
        self.flatten = nn.Flatten()

        self.fc = nn.Linear (in_features= 32*7*7, out_features=10)