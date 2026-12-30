from torch import nn
from torch.nn import functional as F


def widths(task):
    inputs, outputs = (7, 4) if task == "dti" else (48, 3)
    return inputs, 64, 128, 256, 512, 256, 128, 64, outputs


class PlainCNN(nn.Module):
    def __init__(self, task):
        super().__init__()
        self.task = task
        channels = widths(task)
        for i, (a, b) in enumerate(zip(channels, channels[1:]), 1):
            setattr(self, f"conv{i}", nn.Conv3d(a, b, 3, padding=1))
            setattr(self, f"bn{i}", nn.BatchNorm3d(b))

    def forward(self, x):
        for i in range(1, 9):
            x = F.relu(getattr(self, f"bn{i}")(getattr(self, f"conv{i}")(x)))
        return x


class ConvBlock(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv3d(a, b, 3, padding=1), nn.BatchNorm3d(b), nn.ReLU()
        )
        self.conv2 = nn.Sequential(
            nn.Conv3d(b, b, 3, padding=1), nn.BatchNorm3d(b), nn.ReLU()
        )

    def forward(self, x):
        return self.conv2(self.conv1(x))


class ConnectCNN(nn.Module):
    def __init__(self, task):
        super().__init__()
        self.task = task
        ch = widths(task)
        for i in range(1, 5):
            setattr(self, f"conv_blk{i}", ConvBlock(ch[i - 1], ch[i]))
        for i in range(4, 8):
            setattr(self, f"dec_conv_blk{8 - i}", ConvBlock(ch[i], ch[i + 1]))

    def forward(self, x):
        x1 = self.conv_blk1(x)
        x2 = self.conv_blk2(x1)
        x3 = self.conv_blk3(x2)
        x4 = self.conv_blk4(x3)
        x5 = self.dec_conv_blk4(x4)
        x6 = self.dec_conv_blk3(x5 + x3)
        x7 = self.dec_conv_blk2(x6 + x2)
        return self.dec_conv_blk1(x7 + x1)


class SignalBlock(nn.Module):
    def __init__(self, task):
        super().__init__()
        self.net_extrafea = nn.Sequential()
        if task == "dti":
            self.net_extrafea.append(
                nn.Sequential(
                    nn.Conv3d(7, 128, 3, padding=1).double(), nn.ReLU(inplace=True)
                )
            )
            channels, dropout = [128] + [256] * 5, 0.05
        else:
            channels, dropout = [48] + [256] * 6, 0.0
        self.net_process = nn.Sequential(
            *(
                nn.Sequential(
                    nn.Conv1d(a, b, 1), nn.ReLU(inplace=True), nn.Dropout(dropout)
                )
                for a, b in zip(channels, channels[1:])
            ),
            nn.Sequential(nn.Conv1d(256, 64, 1), nn.Conv1d(64, 7, 1)),
        )

    def forward(self, x, mask=None):
        if len(self.net_extrafea):
            x = self.net_extrafea(x.double()).float()
        if mask is not None:
            return self.net_process(x[:, :, mask])
        return self.net_process(x.flatten(2)).view(x.shape[0], 7, *x.shape[2:])


class DimondCNN(nn.Module):
    def __init__(self, task):
        super().__init__()
        self.task = task
        self.img2tensor_net = SignalBlock(task)

    def forward(self, x, mask=None):
        return self.img2tensor_net(x, mask)
