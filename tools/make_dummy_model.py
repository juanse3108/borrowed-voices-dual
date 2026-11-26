"""Create a stand-in TorchScript model with the same interface as an exported RAVE v1 model.

It does NOT use RAVE: it just blurs and slightly distorts the sound, so you can test the
web page and server before your real model is in place.

    python tools/make_dummy_model.py server/models/dummy.ts
"""
import sys

import torch
from torch import nn


class Dummy(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("sampling_rate", torch.tensor(48000))
        kernel = torch.hann_window(65)
        self.register_buffer("kernel", (kernel / kernel.sum()).reshape(1, 1, -1))

    @torch.jit.export
    def encode(self, x):
        return torch.nn.functional.avg_pool1d(x, 2048)

    @torch.jit.export
    def decode(self, z):
        return torch.repeat_interleave(z, 2048, dim=-1)

    def forward(self, x):
        y = torch.nn.functional.conv1d(x, self.kernel, padding=32)
        return torch.tanh(3.0 * y) * 0.8


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "server/models/dummy.ts"
    torch.jit.script(Dummy()).save(out)
    print("wrote", out)
