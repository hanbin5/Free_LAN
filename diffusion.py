import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import math
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def sample_2d_mixture(n_samples=10000):
    centers = torch.tensor([[2.0, 0.0],
                            [-2.0, 0.0],
                            [0.0, 2.0]])
    num_centers = len(centers)

    ids = torch.randint(0, num_centers, (n_samples,))
    x = centers[ids] + torch.randn(n_samples, 2) * 0.3
    return x

data = sample_2d_mixture(20000)
dataset = TensorDataset(data)
dataloader = DataLoader(dataset, batch_size=256, shuffle=True)

T = 1000

def make_beta_schedule(T, start=1e-4, end=0.02):
    return torch.linspace(start, end, T)

betas = make_beta_schedule(T).to(device)
alphas = 1.0 - betas
alpha_bars = torch.cumprod(alphas, dim=0)

class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim 

    def forward(self, t):
        half_dim = self.dim // 2
        freqs = torch.exp(
            torch.linspace(
                math.log(1.0),
                math.log(10000.0),
                half_dim,
                device=t.device
            ) * (-1.0 / (half_dim - 1))
        )

        args = t.unsqueeze(1).float() * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return emb
    
class EpsModel(nn.Module):
    def __init__(self, x_dim=2, time_dim=128, hidden_dim=128):
        super().__init__()
        self.time_mlp = nn.Sequential(
            TimeEmbedding(time_dim),
            nn.Linear(time_dim, hidden_dim),
            nn.SiLU()
        )

        self.net = nn.Sequential(
            nn.Linear(x_dim + hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, x_dim)
        )

    def forward(self, x, t):
        t_emb = self.time_mlp(t)
        h = torch.cat([x, t_emb], dim=-1)
        eps = self.net(h)
        return eps 
    
model = EpsModel.to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

def train(num_epochs=10):
    model.train()
    for epoch in range(1, num_epochs + 1):
        total_loss = 0.0
        for (x0,) in dataloader:
            x0 = x0.to(device)
            bsz = x0.size(0)
            