"""One-component NyTRL reconstruction network, following manuscript Fig. 7."""
import torch
from torch import nn
from torch.nn import functional as F

WINDOW = 6000


def layer(inputs: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv1d(inputs, outputs, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm1d(outputs),
        nn.ReLU(),
    )


def pair(inputs: int, middle: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(layer(inputs, middle), layer(middle, outputs))


def up(x: torch.Tensor) -> torch.Tensor:
    return F.interpolate(x, scale_factor=2, mode="nearest")


class NyTRL(nn.Module):
    """Map a complete normalised observation to its reconstruction, shape B x 1 x 6000."""

    def __init__(self):
        super().__init__()
        self.enc1 = pair(1, 48, 48)
        self.enc2 = pair(48, 48, 48)
        self.enc3 = pair(48, 48, 48)
        self.enc4 = pair(48, 48, 48)
        self.pool = nn.MaxPool1d(2)
        self.bridge = layer(48, 48)
        self.dec4 = pair(96, 96, 96)
        self.dec3 = pair(144, 144, 96)
        self.dec2 = pair(96, 96, 64)
        self.dec1 = pair(64, 64, 32)
        self.output = nn.Conv1d(32, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1:] != (1, WINDOW):
            raise ValueError("Expected shape (batch, 1, 6000).")
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        z = self.bridge(self.pool(e4))
        # Only the 750- and 1500-sample features bypass the bottleneck.
        d4 = self.dec4(torch.cat((up(z), e4), dim=1))
        d3 = self.dec3(torch.cat((up(d4), e3), dim=1))
        d2 = self.dec2(up(d3))
        return self.output(self.dec1(up(d2)))
