"""ConvLSTM encoder-recurrent-decoder (BLUEPRINT §8.3)."""

from __future__ import annotations

import torch
from torch import nn


class ConvLSTMCell(nn.Module):
    def __init__(self, in_ch: int, hidden: int, kernel: int = 3):
        super().__init__()
        self.hidden = hidden
        self.gates = nn.Conv2d(in_ch + hidden, 4 * hidden, kernel, padding=kernel // 2)

    def forward(self, x, state):
        h, c = state
        i, f, o, g = torch.chunk(self.gates(torch.cat([x, h], dim=1)), 4, dim=1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h = torch.sigmoid(o) * torch.tanh(c)
        return h, c


class ConvLSTMNet(nn.Module):
    """Input (B, T, C, H, W) -> logits (B, n_horizons, H, W)."""

    def __init__(self, in_ch: int, enc_ch: int = 64, hidden=(64, 64), kernel: int = 3, n_horizons: int = 3):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_ch, enc_ch // 2, 3, padding=1), nn.BatchNorm2d(enc_ch // 2), nn.ReLU(inplace=True),
            nn.Conv2d(enc_ch // 2, enc_ch, 3, stride=2, padding=1), nn.BatchNorm2d(enc_ch), nn.ReLU(inplace=True),
        )
        chans = [enc_ch, *hidden]
        self.cells = nn.ModuleList(ConvLSTMCell(chans[i], chans[i + 1], kernel) for i in range(len(hidden)))
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(hidden[-1], 32, 2, stride=2), nn.ReLU(inplace=True),
            nn.Conv2d(32, n_horizons, 1),
        )

    def forward(self, x):
        B, T, C, H, W = x.shape
        z = self.encoder(x.reshape(B * T, C, H, W))
        z = z.reshape(B, T, *z.shape[1:])
        states = [
            (z.new_zeros(B, cell.hidden, *z.shape[-2:]), z.new_zeros(B, cell.hidden, *z.shape[-2:]))
            for cell in self.cells
        ]
        for t in range(T):
            inp = z[:, t]
            for k, cell in enumerate(self.cells):
                states[k] = cell(inp, states[k])
                inp = states[k][0]
        return self.decoder(inp)
