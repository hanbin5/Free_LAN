import torch.nn as nn
from model.SinusoidalPositionalEncoding import SinusoidalPositionalEncoding
from model.SoftClamping import SoftClamping

class DeformationField(nn.Module):
    def __init__(self, dim=128):
        super().__init__()

        self.encoder = SinusoidalPositionalEncoding()
        
        self.mlp = nn.Sequential(
            nn.Linear(32, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Linear(dim, 3),
            SoftClamping()
        )

        nn.init.zeros_(self.mlp[-2].weight)
        nn.init.zeros_(self.mlp[-2].bias)

    def xi(self, x):
        return x ** 0.35

    def forward(self, x):
        t = x[:, 3:4]

        x = self.encoder(x)
        x = self.mlp(x)

        x = x * self.xi(t)
        
        return x
    
    