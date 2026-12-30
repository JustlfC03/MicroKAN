import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import t, ttest_rel

METHODS = {
    "dti": (
        "FSL6",
        "FSL32",
        "q-DL",
        "DeepDTI",
        "Plain-CNN",
        "Plain-KAN",
        "Connect-CNN",
    ),
    "noddi": ("Toolbox", "q-DL", "Plain-CNN", "Plain-KAN", "Connect-CNN"),
}
METRICS = {"dti": ("FA", "AD", "RD", "MD"), "noddi": ("fic", "fiso", "ODI")}


def holm(rows):
    ordered = sorted(rows, key=lambda row: row["p"])
    adjusted = 0.0
    for rank, row in enumerate(ordered):
        adjusted = min(1.0, max(adjusted, (len(rows) - rank) * row["p"]))
        row["holm"] = adjusted


def compare(task, records):
    data = {}
    for row in records:
        if "Connect-KAN S83" in row:
            row = dict(row, **{"Connect-KAN": row["Connect-KAN S83"]})
        subject = row["subject"] if "subject" in row else row["Subject"]
        metric = row["metric"] if "metric" in row else row["Parameter"]
        if subject in data.setdefault(metric, {}):
            raise ValueError((subject, metric))
        data[metric][subject] = row
    subjects = sorted(data[METRICS[task][0]])
    n = len(subjects)
    critical = t.ppf(0.975, n - 1) / np.sqrt(n)
    results = []
    for metric in METRICS[task]:
        if sorted(data[metric]) != subjects:
            raise ValueError(metric)

        def values(key):
            return np.array([float(data[metric][s][key]) for s in subjects])

        ref = values("Connect-KAN")
        for method in (*METHODS[task], "Connect-KAN"):
            x = values(method)
            mean = x.mean()
            sd = x.std(ddof=1)
            row = dict(
                metric=metric,
                method=method,
                n=n,
                mean=mean,
                sd=sd,
                ci_low=mean - critical * sd,
                ci_high=mean + critical * sd,
            )
            if method != "Connect-KAN":
                diff = x - ref
                row.update(
                    p=ttest_rel(x, ref).pvalue, dz=diff.mean() / diff.std(ddof=1)
                )
            results.append(row)
    for fsl32 in (False, True):
        holm(
            [
                row
                for row in results
                if "p" in row and (row["method"] == "FSL32") == fsl32
            ]
        )
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=METHODS)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.input.open(encoding="utf-8-sig") as f:
        rows = compare(args.task, csv.DictReader(f))
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "metric",
                "method",
                "n",
                "mean",
                "sd",
                "ci_low",
                "ci_high",
                "p",
                "holm",
                "dz",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
