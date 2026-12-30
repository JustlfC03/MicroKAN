import math

import numpy as np
import torch
from scipy.special import hyp1f1


class Hypergeometric(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        k = x.detach().cpu().numpy()
        ctx.save_for_backward(x)
        return x.new_tensor(hyp1f1(0.5, 1.5, k))

    @staticmethod
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        k = x.detach().cpu().numpy()
        return grad * x.new_tensor(hyp1f1(1.5, 2.5, k) / 3.0)


def noddi_signal(b, v, device):
    from dipy.data import HemiSphere, get_sphere
    from dipy.reconst.shm import real_sph_harm, real_sym_sh_mrtrix

    def array(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device)

    sphere = get_sphere("symmetric724")
    hemi = HemiSphere(phi=sphere.phi, theta=sphere.theta)
    directions = array(hemi.vertices)
    basis = real_sym_sh_mrtrix(14, hemi.theta, hemi.phi)[0]
    inverse = array(np.linalg.pinv(basis).T)
    angles = np.linspace(0, np.pi / 2, 10)
    parallel = array(np.cos(angles)) ** 2
    perpendicular = array(np.sin(angles)) ** 2
    isotropic = torch.exp(-array(b * 1e6) * 3.0e-9)
    shells = []
    for i, order in enumerate((6, 8, 10), 1):
        idx = np.flatnonzero(np.abs(b - 1000 * i) < 100)
        beta = float(b[idx].mean() * 1e6)
        x, y, z = v[idx].T
        polar = np.arccos(z / np.linalg.norm(v[idx], axis=1))
        azimuth = np.arctan2(y, x)
        design = array(real_sym_sh_mrtrix(order, polar, azimuth)[0].T)
        n = np.arange(0, order + 1, 2)
        rh = real_sph_harm(np.zeros_like(n), n, angles[:, None], np.zeros((10, 1)))
        kernel = array(np.linalg.pinv(rh).T)
        stick = torch.exp(-beta * 1.7e-9 * parallel) @ kernel
        factors = array(np.repeat(np.sqrt(4 * math.pi / (2 * n + 1)), 2 * n + 1))
        repeats = torch.as_tensor(2 * n + 1, device=device)
        shells.append((idx, beta, design, kernel, stick, factors, repeats))

    def signal(raw, s0):
        volumes = torch.softmax(raw[:, :2], dim=1)
        theta, phi = raw[:, 2], raw[:, 3]
        axis = torch.stack(
            (theta.sin() * phi.cos(), theta.sin() * phi.sin(), theta.cos())
        )
        k = raw[:, 4:5]
        kappa = torch.relu(k) + 0.5 * (k > 0) + torch.sigmoid(k) * (k < 0)
        fic = torch.sigmoid(raw[:, 5:6])
        density = torch.exp(kappa * (directions @ axis).T ** 2) / (
            4 * math.pi * Hypergeometric.apply(kappa)
        )
        dist = density @ inverse
        bundle = raw.new_ones(len(raw), len(b))
        for idx, beta, design, kernel, stick, factors, repeats in shells:
            zeppelin = (
                torch.exp(
                    -beta * (1.7e-9 * parallel + 1.7e-9 * (1 - fic) * perpendicular)
                )
                @ kernel
            )
            coeff = fic * stick + (1 - fic) * zeppelin
            kernel_sh = torch.repeat_interleave(
                coeff, repeats, dim=1, output_size=design.shape[0]
            )
            bundle[:, idx] = (dist[:, : design.shape[0]] * kernel_sh * factors) @ design
        return s0 * (volumes[:, :1] * isotropic + volumes[:, 1:2] * bundle)

    return signal
