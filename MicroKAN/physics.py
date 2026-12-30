import math

import numpy as np
import torch
from scipy.special import expit


def schedule(i):
    assert 0 <= i < 6000
    if i < 200:
        return 2e-06 + 1.8e-05 * (i + 1) / 200.0
    return 2e-06 + 9e-06 * (1.0 + math.cos(math.pi * (i - 200) / 5799.0))


def decode_tensor(raw, base, d):
    a, b, c, g, h, j = raw[:, :6].unbind(dim=1)
    offset = math.sqrt(d - 0.01)
    a = offset + 0.9 * torch.tanh(a / 3.0)
    g = offset + 0.9 * torch.tanh(g / 3.0)
    j = offset + 0.9 * torch.tanh(j / 3.0)
    b = 0.9 * torch.tanh(b / math.sqrt(18.0))
    c = 0.9 * torch.tanh(c / math.sqrt(18.0))
    h = 0.9 * torch.tanh(h / math.sqrt(18.0))
    xx = a * a + b * b + c * c + 0.01
    yy = b * b + g * g + h * h + 0.01
    zz = c * c + h * h + j * j + 0.01
    xy = b * (a + g) + c * h
    xz = c * (a + j) + b * h
    yz = h * (j + g) + b * c
    s0 = base[:, 0] * (
        0.01
        + 0.99
        * torch.nn.functional.softplus(0.7 * raw[:, 6] + math.log(math.expm1(1.0)))
    )
    return torch.stack([xx, xy, xz, yy, yz, zz, s0], dim=1)


def encode(image, base):
    norm = image / base
    mean = norm[:, 1:].mean(dim=1, keepdim=True)
    return torch.cat([norm[:, :1], mean + 3.0 * (norm[:, 1:] - mean)], dim=1)


def decode_noddi(raw):
    a = raw.astype(np.float64)
    k = a[:, 4]
    return np.column_stack(
        [
            expit(a[:, 5]),
            expit(a[:, 0] - a[:, 1]),
            np.arctan2(1, np.where(k > 0, k + 0.5, np.where(k < 0, expit(k), 0)))
            * 2
            / np.pi,
        ]
    )
