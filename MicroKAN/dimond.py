import itertools

import numpy as np
import torch
from scipy.ndimage import binary_dilation, gaussian_filter

from data import checkpoint, diffusion, grid, load_weights, seed, tensor, vectors
from denoise import denoise_dti, denoise_noddi
from model import MicroKAN
from physics import decode_noddi, decode_tensor, encode, schedule
from watson import noddi_signal


def scales(raw, mask):
    vol = raw.astype(np.float64) / np.median(raw[..., 0][mask])
    vol[vol <= 0] = 2e-16
    vol = vol.astype(np.float32)
    keep = mask & (vol[..., 0] > 0.15)
    d = float(-np.log(np.median(vol[keep, 1:] / vol[keep, :1])))
    return vol, d


def local_b0(volume, mask):
    def smooth(x):
        return gaussian_filter(x, 0.8, mode="constant", truncate=2.5)

    base = smooth(volume[..., 0] * mask) / np.maximum(smooth(mask.astype("f4")), 1e-6)
    return np.where(mask, np.maximum(base, 0.15), 1.0).astype(np.float32)


def normalize_noddi(raw, mask):
    b0 = raw[..., :3][binary_dilation(mask)].astype(float)
    scale = np.median(b0.sum(1) / np.maximum(1, (b0 > 2.0e-16).sum(1)))
    return raw.astype(np.float64) / scale


def acquisition(v):
    n = (v * v).sum(axis=1)
    return v / np.where(n == 0, 1.0, n)[:, None]


def design(b, v, device):
    x, y, z = acquisition(v).T
    matrix = (
        np.stack([x * x, 2 * x * y, 2 * x * z, y * y, 2 * y * z, z * z])
        * b[None]
        / 1000.0
    )
    return torch.as_tensor(matrix, dtype=torch.float32, device=device)


def update(model, optimizer, loss):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()


def fit_tensor(model, volume, mask, support, d, matrix, device, steps, refine):
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-6)
    boxes = grid(mask)
    base = local_b0(volume, mask)
    order = torch.Generator().manual_seed(2022)
    step = 0
    while step < steps:
        for index in torch.randperm(len(boxes) * 2, generator=order).tolist()[:20]:
            sl = boxes[index % len(boxes)]

            def block(arr):
                a = arr[sl]
                return tensor(a[::-1] if index >= len(boxes) else a, device)

            brain = block(mask)[0, 0].bool()
            x = block(volume)
            scale = block(base)
            weights = block(support)[0, :, brain]
            raw = model(encode(x, scale))[0, :, brain][None]
            p = decode_tensor(raw, scale[0, 0, brain][None, None], d)[0]
            signal = p[6:] * torch.exp(-(p[:6].T @ matrix).T)
            loss = ((x[0, :, brain] - signal).square() * weights).mean()
            optimizer.param_groups[0]["lr"] = 2e-6 if refine else schedule(step)
            update(model, optimizer, loss)
            step += 1
            if step % 100 == 0:
                print(step, loss.item(), flush=True)
            if step == steps:
                break


def fit_noddi(model, raw, mask, b, v, device):
    volume = normalize_noddi(raw, mask).astype(np.float32)
    valid = (raw >= 2.0e-16) & (raw[..., :3] > 2.0e-16).any(-1, keepdims=True)
    brain = binary_dilation(mask)
    boxes = grid(brain, local=True, pad=1)
    simulate = noddi_signal(b, v, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1.0e-4)
    step = 0
    while step < 19980:
        for i in torch.randperm(len(boxes)).tolist():
            sl = boxes[i]
            roi = brain[sl].copy()
            roi[[0, -1], :, :] = False
            roi[:, [0, -1], :] = False
            roi[:, :, [0, -1]] = False
            if not roi.any():
                continue
            x = tensor(volume[sl], device)
            output = model(x)[0, :, roi].T
            target = x[0, :, roi].T
            pred = simulate(output, target[:, :3].mean(1, keepdim=True))
            weights = tensor(valid[sl], device)[0, :, roi].T
            loss = ((target - pred).square() * weights).mean()
            update(model, optimizer, loss)
            step += 1
            if step % 100 == 0:
                print(step, loss.item(), flush=True)
            if step == 19980:
                break


def train(args):
    for s in args.subjects:
        seed(2022)
        out = checkpoint(args, s)
        out.parent.mkdir(parents=True, exist_ok=True)
        folder = args.data / s
        raw, mask, _, b, idx = diffusion(folder, args.task)
        v = vectors(folder, idx)
        model = MicroKAN(args.method, args.task).to(args.device).train()
        if args.initial:
            load_weights(
                model,
                args.initial / s / "final.pth"
                if args.initial.is_dir()
                else args.initial,
            )
        if args.task == "dti":
            vol, d = scales(raw, mask)
            support = (raw >= 2e-16) & (raw[..., :1] > 2e-16)
            matrix = design(b, v, args.device)
            if not args.initial:
                fit_tensor(
                    model, vol, mask, support, d, matrix, args.device, 6000, False
                )
                torch.save(model.state_dict(), out.with_name("initial.pth"))
            fit_tensor(
                model,
                denoise_dti(vol, mask),
                mask,
                support,
                d,
                matrix,
                args.device,
                2400,
                True,
            )
        else:
            fit_noddi(model, raw, mask, b, v, args.device)
        torch.save(model.state_dict(), out)


def parameters(p, mask):
    array = p[mask]
    tensor_matrix = array[:, [0, 1, 2, 1, 3, 4, 2, 4, 5]].reshape(-1, 3, 3)
    eig, vec = np.linalg.eigh(tensor_matrix)
    md = eig.mean(1)
    fa = np.sqrt(
        1.5 * np.sum((eig - md[:, None]) ** 2, axis=1) / np.sum(eig**2, axis=1)
    )
    maps = {}
    for tag, a in dict(
        FA=fa,
        AD=eig[:, 2] / 1000.0,
        MD=md / 1000.0,
        RD=eig[:, :2].mean(1) / 1000.0,
        V1=vec[:, :, 2],
    ).items():
        volume = np.zeros(mask.shape + a.shape[1:], np.float32)
        volume[mask] = a
        maps[tag] = volume
    return maps


@torch.inference_mode()
def predict(model, raw, mask, device):
    dti = model.task == "dti"
    if dti:
        vol, d = scales(raw, mask)
        vol = denoise_dti(vol, mask)
        base = local_b0(vol, mask)
        boxes = grid(mask)
    else:
        vol = denoise_noddi(normalize_noddi(raw, mask), mask)
        boxes = grid(binary_dilation(mask), local=True, pad=1)
    acc = np.zeros((*mask.shape, 7), np.float64)
    count = np.zeros(mask.shape, np.float64)
    ramp = np.minimum(1, np.minimum(np.arange(64) + 1, 64 - np.arange(64)) / 9.0)
    if dti:
        ramp = np.sin(ramp * np.pi / 2.0) ** 2
    for sl in boxes:
        m = mask[sl]
        if not m.any():
            continue
        loc = np.where(m)
        w = np.prod([ramp[t] for t in loc], axis=0)
        x = tensor(vol[sl], device)
        if dti:
            scale = tensor(base[sl], device)
            x = encode(x, scale)
        for flip in itertools.product([0, 1], repeat=3) if dti else [()]:
            axes = [k + 2 for k, v in enumerate(flip) if v]
            output = model(x.flip(axes)).flip(axes)[0, :, m]
            if dti:
                output = decode_tensor(output[None], scale[0, 0, m][None, None], d)[0]
            acc[sl][m] += output.T.cpu().numpy() * w[:, None]
            count[sl][m] += w
    pred = np.zeros_like(acc, dtype=np.float32)
    pred[mask] = acc[mask] / count[mask, None]
    if dti:
        return parameters(pred, mask)
    pred[mask, :3] = decode_noddi(pred[mask])
    return {k: pred[..., i] for i, k in enumerate(("fic", "fiso", "ODI"))}
