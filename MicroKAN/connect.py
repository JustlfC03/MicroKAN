import copy
import math
import random

import numpy as np
import torch
from torch.nn import functional as F

from data import (
    TARGETS,
    checkpoint,
    diffusion,
    grid,
    load_weights,
    run_folder,
    seed,
    target,
    tensor,
    tissue,
)
from model import build_model


def forward(model, x):
    brain = x.abs().sum(1, keepdim=True) > 0
    if model.task == "dti":
        b = x[:, :1]
        ratio = ((x[:, 1:] / b.clamp_min(300.0) - 0.45).clamp(-0.6, 1.1)) * 3
        norm = torch.cat([(b / 4000.0 - 1).clamp(-1, 3), ratio], 1) * (b > 0)
        q = model(norm).float()
        return (
            q.new_tensor([0.25, 0.8, 1.1, 0.65])[None, :, None, None, None] + 0.15 * q
        )
    s = x[:, :3].mean(1, keepdim=True).clamp_min(300.0)
    b = (x[:, :3] / 4000.0 - 1.0).clamp(-1.0, 3.0)
    u = (x[:, 3:] / s).clamp(0.0, 1.5)
    norm = (
        torch.cat(
            [
                b,
                4 * (u[:, :15] - 0.42),
                5 * (u[:, 15:30] - 0.25),
                6 * (u[:, 30:] - 0.18),
            ],
            1,
        )
        * brain
    )
    q = model(norm).float()
    values = q * 200.0 + q.new_tensor([150.0, 600.0, 460.0])[None, :, None, None, None]
    return values if model.training else values.clamp(0.0, 1000.0)


def window():
    a = np.arange(64, dtype=np.float32)
    v = np.minimum(1, (np.minimum(a, 63 - a) + 1) / 8)
    return v[:, None, None] * v[None, :, None] * v[None, None, :]


def prepare(folder, task, cache, use_tissue=True):
    cache.mkdir(parents=True, exist_ok=True)
    x, m, *_ = diffusion(folder, task)
    y = np.stack([target(folder, task, k) for k in TARGETS[task]], -1)
    arrays = {"image": x, "brain": m, "target": y}
    if task == "dti" and use_tissue:
        arrays["tissue"] = tissue(folder)
    for key, v in arrays.items():
        np.save(cache / key, v)
    result = {k: np.load(cache / f"{k}.npy", mmap_mode="r") for k in arrays}
    result["boxes"] = grid(m)
    return result


def crop(sl, item, task, refine, index, rng):
    if refine and min(item["brain"].shape) >= 64 and rng.random() < 0.8:
        origin = [
            min(n - 64, max(0, s.start + rng.randint(-9, 9)))
            for s, n in zip(sl, item["brain"].shape)
        ]
        moved = tuple(slice(i, i + 64) for i in origin)
        if np.count_nonzero(item["tissue"][moved]) >= 2048:
            sl = moved
    if task == "noddi" and min(item["brain"].shape) >= 64 and index % 4:
        for _ in range(5):
            origin = [s.start + rng.randint(0, 24) for s in sl]
            moved = tuple(slice(i, i + 40) for i in origin)
            if item["brain"][moved].mean() > 0.1:
                sl = moved
                break
    return sl


def batches(items, task, refine, device, rng):
    if task == "noddi":
        pool = list(items)
        rng.shuffle(pool)
    else:
        pool = rng.sample(items, len(items))
    for item in pool:
        boxes = list(item["boxes"])
        if task == "noddi":
            rng.shuffle(boxes)
        else:
            boxes = rng.sample(boxes, len(boxes))
        for index, sl in enumerate(boxes):
            sl = crop(sl, item, task, refine, index, rng)
            flip = (
                tuple(
                    slice(None, None, -1 if rng.random() < 0.5 else 1) for _ in range(3)
                )
                if task == "noddi"
                else (...,)
            )

            def get(name):
                return tensor(item[name][sl][flip].copy(), device)

            mask = get("brain")
            yield (
                get("image") * mask,
                mask,
                get("target"),
                get("tissue") if refine else None,
            )


def objective(task, pred, brain, truth, roi=None, taper=None):
    if task == "noddi":
        err = F.smooth_l1_loss(pred, truth * 1000.0, beta=15.0, reduction="none")
        return (err * brain).sum() / (3 * brain.sum().clamp_min(1.0))
    truth = (
        truth
        * truth.new_tensor([1.0, 1000.0, 1000.0, 1000.0])[None, :, None, None, None]
    )
    weights, penalty, beta = (
        ([1.4, 1.0, 1.0, 1.0], 0.25, 0.015)
        if roi is None
        else ([2.8, 1.0, 1.0, 1.2], 0.20, 0.007)
    )
    err = F.smooth_l1_loss(pred, truth, beta=beta, reduction="none")
    gap = (pred[:, 2:3] + 2 * pred[:, 3:4]) / 3 - pred[:, 1:2]
    loss = (err * pred.new_tensor(weights)[None, :, None, None, None]).sum(
        1, keepdim=True
    ) + penalty * gap.abs()
    if roi is not None:
        brain = (0.1 * brain + 0.9 * roi * brain) * (0.25 + 0.75 * taper)
    return (loss * brain).sum() / brain.sum().clamp_min(1.0)


def rate(task, epoch, step, total, refine):
    if refine:
        return (
            4.5e-5
            * (0.09 + 0.455 * (1 + math.cos(step * math.pi / max(total - 1, 1))))
            * min(1.0, 0.1 + 0.9 * (step + 1) / 100)
        )
    phase = max(epoch - 5, 0) / 95 if task == "dti" else (epoch - 1) / 179
    return 3e-4 * min(1, epoch / 5) * (0.1 + 0.45 * (1 + math.cos(math.pi * phase)))


def fit(model, items, epochs, device, refine=False):
    task = model.task
    model.train()
    ema = copy.deepcopy(model).requires_grad_(False).eval() if refine else None
    optimizer = (
        torch.optim.AdamW(
            model.parameters(),
            lr=4.5e-5,
            betas=(0.9, 0.995),
            weight_decay=0.0001,
            fused=device.startswith("cuda"),
        )
        if refine
        else torch.optim.Adam(model.parameters(), lr=0.0003)
    )
    rng = random.Random(2026122907) if refine else random
    taper = torch.from_numpy(window())[None, None].to(device)
    total = epochs * sum(len(item["boxes"]) for item in items)
    step = 0
    limit = 500.0 if task == "noddi" else (5.0 if refine else 10.0)
    mixed = device.startswith("cuda") and torch.cuda.is_bf16_supported()
    for epoch in range(1, epochs + 1):
        losses = []
        for x, mask, truth, roi in batches(items, task, refine, device, rng):
            optimizer.param_groups[0]["lr"] = rate(task, epoch, step, total, refine)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=mixed):
                pred = forward(model, x)
            block_window = taper[..., : mask.shape[2], : mask.shape[3], : mask.shape[4]]
            loss = objective(task, pred, mask, truth, roi, block_window)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), limit, error_if_nonfinite=True
            )
            optimizer.step()
            if refine:
                with torch.no_grad():
                    torch._foreach_lerp_(
                        list(ema.parameters()),
                        [p.detach() for p in model.parameters()],
                        1.0 - 0.99,
                    )
            step += 1
            losses.append(loss.item())
        print(epoch, step, np.mean(losses), flush=True)
    return ema if refine else model


def train(args):
    seed(20261229 if args.task == "dti" else 20261228)
    out = checkpoint(args)
    out.parent.mkdir(exist_ok=True, parents=True)
    items = [
        prepare(args.data / s, args.task, run_folder(args.cache, args) / s)
        for s in args.subjects
    ]
    model = build_model(args).to(args.device)
    if args.task == "dti":
        if args.initial:
            load_weights(model, args.initial)
        else:
            fit(model, items, args.epochs or 100, args.device)
            torch.save(model.state_dict(), out.with_name("initial.pth"))
        seed(2026122907)
        model = fit(model, items, args.refine_epochs or 18, args.device, True)
    else:
        if args.initial:
            load_weights(model, args.initial)
        fit(model, items, args.epochs or 180, args.device)
    torch.save(model.state_dict(), out)


@torch.inference_mode()
def predict(model, raw, mask, device):
    task = model.task
    names = TARGETS[task]
    pred = np.zeros((*mask.shape, len(names)), np.float32)
    count = np.zeros(mask.shape, np.float32)
    win = window() if task == "dti" else np.ones((64,) * 3, np.float32)
    for sl in grid(mask):
        m = mask[sl][..., None]
        block = tensor(raw[sl] * m, device)
        vals = forward(model, block)[0].movedim(0, -1).cpu().numpy()
        weight = win[: m.shape[0], : m.shape[1], : m.shape[2]]
        pred[sl] += vals * m * weight[..., None]
        count[sl] += weight
    pred /= np.maximum(count[..., None], 1e-8)
    if task == "dti":
        v = np.array([0.0, -3.0, 1.0, 2.0])
        pred = (pred - (pred @ v)[..., None] * v / 14).astype("f4")
        pred[..., 0] = np.clip(pred[..., 0], 0, 1)
        pred[..., 1:] /= 1000.0
    else:
        pred /= 1000.0
    return dict(zip(names, np.moveaxis(pred, -1, 0)))
