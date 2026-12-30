import argparse
import itertools
import random
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

TARGETS = {"dti": ("FA", "MD", "AD", "RD"), "noddi": ("fiso", "fic", "ODI")}
RAW_NAMES = {"AD": "L1", "fic": "ficvf", "ODI": "odi"}


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("method", choices=("connect", "dimond", "plain"))
    p.add_argument("task", choices=("dti", "noddi"))
    p.add_argument("--backbone", choices=("cnn", "kan"), default="kan")
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--subjects", required=True, nargs="+")
    p.add_argument("--checkpoints", default=Path("checkpoints"), type=Path)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p


def seed(value):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)


def run_folder(root, args):
    name = args.method if args.backbone == "kan" else args.method + "_cnn"
    return root / name / args.task


def checkpoint(args, subject=None):
    folder = run_folder(args.checkpoints, args)
    return (
        folder / "final.pth"
        if args.method != "dimond"
        else folder / subject / "final.pth"
    )


def load_weights(model, path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("state_dict", "model_state_dict", "model", "weights"):
        if key in state:
            state = state[key]
            break
    model.load_state_dict(state)


def volume(path):
    return np.asarray(nib.load(str(path)).dataobj, dtype=np.float32).squeeze()


def diffusion(folder, task):
    name = folder.name
    d = folder / "diff"
    stem = d / f"{name}_diff"
    b = np.loadtxt(stem.with_suffix(".bval")).ravel()
    counts = (1, 6) if task == "dti" else (3, 15, 15, 15)
    idx = np.concatenate(
        [np.flatnonzero(abs(b - 1000 * i) < 100)[:n] for i, n in enumerate(counts)]
    )
    if len(idx) != sum(counts):
        raise ValueError(f"{name}: expected {counts} volumes")
    mask = volume(d / f"{name}_diff_mask.nii.gz") > 0.5
    image = nib.load(str(stem.with_suffix(".nii.gz")))
    raw = np.asarray(image.dataobj[..., : int(idx.max()) + 1], np.float32)[..., idx]
    return np.ascontiguousarray(raw), mask, image.affine, b[idx], idx


def vectors(folder, idx):
    v = np.loadtxt(folder / "diff" / f"{folder.name}_diff.bvec")
    if v.shape[0] == 3:
        v = v.T
    return v[idx]


def target(folder, task, key):
    tag = RAW_NAMES.get(key, key)
    if task == "dti":
        return volume(folder / "dti" / f"{folder.name}_dti_{tag}.nii.gz")
    path = folder / "diff-Gt-matlab" / f"{folder.name}noddiparameters_{tag}.nii"
    return volume(path if path.is_file() else path.with_suffix(".nii.gz"))


def tissue(folder):
    return volume(folder / "aparc+aseg-diff" / "MASK_BRAIN_TISSUE.nii.gz") > 0.5


def starts(axis, size, pad=0):
    lo, hi = int(axis.min()), int(axis.max())
    n = int(np.ceil((hi - lo + 1) / 64)) + pad
    if hi - lo + 1 < 64:
        return [max(0, min(lo, size - 64))]
    return np.rint(np.linspace(lo, hi - 63, n)).astype(int)


def grid(mask, local=False, pad=0):
    x, y, z = np.nonzero(mask)
    if not len(z):
        raise ValueError("Empty brain mask")
    boxes = []
    for k in starts(z, mask.shape[2], pad):
        if local:
            x, y, _ = np.nonzero(mask[:, :, k : k + 64])
            if not len(x):
                continue
        for i, j in itertools.product(
            starts(x, mask.shape[0], pad), starts(y, mask.shape[1], pad)
        ):
            boxes.append((slice(i, i + 64), slice(j, j + 64), slice(k, k + 64)))
    if not local:
        boxes.sort(key=lambda sl: tuple(t.start for t in sl))
    return boxes


def tensor(arr, device):
    if arr.ndim == 3:
        arr = arr[..., None]
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(3, 0, 1, 2)))[None].to(
        device, dtype=torch.float32
    )


def save_maps(folder, maps, affine):
    folder.mkdir(exist_ok=True, parents=True)
    for name, arr in maps.items():
        nib.save(
            nib.Nifti1Image(arr.astype(np.float32), affine),
            str(folder / f"{name}.nii.gz"),
        )
