import torch
import torch.nn as nn
import numpy as np

class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, input_dim=4, num_freqs=4):
        super().__init__()
        self.input_dim = input_dim
        self.num_freqs = num_freqs

        self.freq_bands = 2 ** torch.arange(num_freqs)

    def forward(self, x):
        freq_bands = self.freq_bands.to(x.device)

        embeds = []
        for freq in freq_bands:
            embeds.append(torch.sin(x * freq * torch.pi))
            embeds.append(torch.cos(x * freq * torch.pi))

        return torch.cat(embeds, dim=-1)