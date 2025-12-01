import torch.nn as nn
import torch

class SoftClamping(nn.Module):
    def __init__(self, limit=0.5):
        super().__init__()
        self.limit = limit
    
    def forward(self, x):
        return torch.tanh(x / self.limit) * self.limit