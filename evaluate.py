import csv
from pathlib import Path

import numpy as np

from data import TARGETS, parser, run_folder, target, tissue, volume


def errors(pred, ref, key):
    if key == "V1":
        scale = np.linalg.norm(pred, axis=1) * np.linalg.norm(ref, axis=1)
        valid = np.isfinite(scale) & (scale > 0)
        if not valid.any():
            raise ValueError("No valid V1 pairs in the brain tissue mask")
        dot = np.abs((pred[valid] * ref[valid]).sum(-1))
        return np.degrees(np.arccos(np.clip(dot / scale[valid], 0, 1)))
    return np.abs(pred - ref) * (1000.0 if key in ("AD", "MD", "RD") else 1.0)


def interval(values):
    rng = np.random.default_rng(0)
    n = len(values)
    draws = [values[rng.integers(0, n, size=n)].mean() for _ in range(2000)]
    return np.percentile(draws, [2.5, 97.5])


def evaluate(args):
    out = run_folder(args.output, args)
    keys = TARGETS[args.task]
    angular = args.method == "dimond" and args.task == "dti"
    if angular:
        keys = ("FA", "MD", "AD", "V1")
    rows = []
    for s in args.subjects:
        folder = args.data / s
        if args.task == "noddi":
            mask = volume(folder / "diff" / f"{s}_diff_mask.nii.gz") > 0.5
        else:
            mask = tissue(folder)
        for key in keys:
            ref = target(folder, args.task, key)[mask].astype(np.float64)
            pred = volume(out / s / f"{key}.nii.gz")[mask].astype(np.float64)
            values = errors(pred, ref, key)
            row = dict(subject=s, metric=key, mae=values.mean())
            if args.bootstrap and not angular:
                row["low"], row["high"] = interval(values)
            rows.append(row)
    with (out / "metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    p = parser()
    p.add_argument("--output", type=Path, default=Path("predictions"))
    p.add_argument("--bootstrap", action="store_true")
    evaluate(p.parse_args())
