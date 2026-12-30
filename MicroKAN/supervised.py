import numpy as np
import torch

from connect import prepare
from data import TARGETS, checkpoint, grid, load_weights, run_folder, seed, tensor
from model import build_model


def protocol(args):
    if args.backbone == "kan":
        return (1e-6 if args.task == "dti" else 1e-5), None
    if args.task == "noddi":
        return 0.1, 30
    if args.method == "connect":
        return 0.1, 80
    return 1e-4, None


def units(task):
    return np.array(
        [1, 1000, 1000, 1000] if task == "dti" else [1000] * 3, dtype=np.float32
    )


def train(args):
    seed(2022)
    out = checkpoint(args)
    out.parent.mkdir(exist_ok=True, parents=True)
    cache = run_folder(args.cache, args)
    items = [
        prepare(args.data / s, args.task, cache / s, use_tissue=False)
        for s in args.subjects
    ]
    model = build_model(args).to(args.device).train()
    if args.initial:
        load_weights(model, args.initial)
    lr, selected = protocol(args)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scale = torch.as_tensor(units(args.task), device=args.device)[
        None, :, None, None, None
    ]
    epochs = args.epochs or 100
    if selected is None or selected >= epochs:
        selected = epochs - 1
    for index in range(epochs):
        losses = []
        for item in items:
            for sl in item["boxes"]:
                x = tensor(item["image"][sl].copy(), args.device)
                m = tensor(item["brain"][sl].copy(), args.device)
                y = tensor(item["target"][sl].copy(), args.device)
                optimizer.zero_grad(set_to_none=True)
                loss = (model(x * m) * m - y * scale).square().sum(dim=1).mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite supervised loss")
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
        print(index + 1, np.mean(losses), flush=True)
        if index == selected:
            torch.save(model.state_dict(), out)
    if selected != epochs - 1:
        torch.save(model.state_dict(), out.with_name("last.pth"))


@torch.inference_mode()
def predict(model, raw, mask, device):
    names = TARGETS[model.task]
    maps = np.zeros((*mask.shape, len(names)), np.float32)
    count = np.zeros(mask.shape, np.float32)
    for sl in grid(mask):
        brain = mask[sl][..., None]
        x = tensor(raw[sl] * brain, device)
        maps[sl] += model(x)[0].movedim(0, -1).cpu().numpy() * brain
        count[sl] += 1
    maps /= np.maximum(count[..., None], 1) * units(model.task)
    return dict(zip(names, np.moveaxis(maps, -1, 0)))
