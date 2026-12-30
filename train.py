from pathlib import Path

import connect
import dimond
import supervised
from data import parser


def main():
    p = parser()
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--initial", type=Path)
    p.add_argument("--epochs", type=int)
    p.add_argument("--refine-epochs", type=int)
    p.add_argument("--steps", type=int)
    p.add_argument("--refine-steps", type=int)
    args = p.parse_args()
    for option in ("epochs", "refine_epochs", "steps", "refine_steps"):
        n = getattr(args, option)
        if n is not None and n <= 0:
            p.error(f"--{option.replace('_', '-')} must be positive")
    if args.method == "dimond":
        if args.epochs or args.refine_epochs:
            p.error("Use --steps for subject-specific optimization")
        if args.backbone == "cnn" and args.refine_steps:
            p.error("--refine-steps applies to DIMOND-KAN")
        if args.initial and len(args.subjects) > 1 and not args.initial.is_dir():
            p.error("Provide a directory of subject-specific checkpoints")
        dimond.train(args)
        return
    if args.steps or args.refine_steps:
        p.error("Use --epochs for supervised training")
    if args.refine_epochs and (args.method, args.backbone, args.task) != (
        "connect",
        "kan",
        "dti",
    ):
        p.error("--refine-epochs applies to Connect-KAN DTI")
    if args.method == "connect" and args.backbone == "kan":
        connect.train(args)
    else:
        supervised.train(args)


if __name__ == "__main__":
    main()
