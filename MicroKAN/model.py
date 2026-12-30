import torch
from torch import nn
from torch.nn import functional as F


class GramConv3d(nn.Module):
    def __init__(self, inputs, outputs, reflect=False):
        super().__init__()
        self.reflect = reflect
        self.base_activation = nn.SiLU()
        inner = max(inputs, outputs) // 4
        mode = "reflect" if reflect else "zeros"
        self.base_conv = nn.ModuleList(
            [nn.Conv3d(inputs, outputs, 3, padding=1, padding_mode=mode, bias=False)]
        )
        self.inner_proj = nn.ModuleList([nn.Conv3d(inputs, inner, 1, bias=False)])
        self.out_proj = nn.ModuleList([nn.Conv3d(inner, outputs, 1, bias=False)])
        self.layer_norm = nn.ModuleList([nn.InstanceNorm3d(outputs)])
        self.poly_weights = nn.Parameter(torch.randn(1, inner, 4 * inner, 3, 3, 3))
        self.beta_weights = nn.Parameter(torch.zeros(4))
        for conv in (self.base_conv, self.inner_proj, self.out_proj):
            nn.init.kaiming_uniform_(conv[0].weight, nonlinearity="linear")
        nn.init.kaiming_uniform_(self.poly_weights, nonlinearity="linear")
        nn.init.normal_(self.beta_weights, std=1 / (27 * inputs * 4))

    def gram_poly(self, x):
        basis = [torch.ones_like(x), x]
        for m in (2, 3):
            n = m - 1
            beta = (
                (m + n)
                * (m - n)
                * n**2
                / (m**2 / (4 * n**2 - 1))
                * self.beta_weights[n]
            )
            basis.append(x * basis[-1] - beta * basis[-2])
        return torch.cat(basis, dim=1)

    def forward(self, x):
        base = self.base_conv[0](self.base_activation(x))
        h = self.inner_proj[0](x).tanh().contiguous()
        h = self.base_activation(self.gram_poly(h))
        if self.reflect:
            h = F.pad(h, (1,) * 6, mode="reflect")
        h = F.conv3d(h, self.poly_weights[0], padding=0 if self.reflect else 1)
        return self.base_activation(self.layer_norm[0](self.out_proj[0](h) + base))


class MicroKAN(nn.Module):
    def __init__(self, method, task):
        super().__init__()
        self.method = method
        self.task = task
        widths = [7 if task == "dti" else 48, 64, 128, 256, 512, 256, 128, 64]
        outputs = 7 if method == "dimond" else (4 if task == "dti" else 3)
        for i, (src, dst) in enumerate(zip(widths, widths[1:]), 1):
            setattr(
                self,
                f"conv{i}",
                GramConv3d(src, dst, method == "dimond" and task == "noddi"),
            )
        self.conv8 = nn.Conv3d(64, outputs, 3, padding=1)

    def forward(self, x):
        if self.method == "plain":
            for i in range(1, 9):
                x = getattr(self, f"conv{i}")(x)
            return x
        x1 = self.conv1(x)
        x2 = self.conv2(x1)
        x3 = self.conv3(x2)
        x4 = self.conv4(x3)
        x5 = self.conv5(x4)
        x6 = self.conv6(x5 + x3)
        x7 = self.conv7(x6 + x2)
        return self.conv8(x7 + x1)


def build_model(args):
    if args.backbone == "kan":
        return MicroKAN(args.method, args.task)
    from cnn import ConnectCNN, DimondCNN, PlainCNN

    cls = {"connect": ConnectCNN, "dimond": DimondCNN, "plain": PlainCNN}
    return cls[args.method](args.task)
