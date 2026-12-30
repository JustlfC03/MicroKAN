from pathlib import Path

import connect
import dimond
from data import parser


def main():
    p = parser()
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--initial", type=Path)
    args = p.parse_args()
    if args.method == "connect":
        if args.initial and args.task != "dti":
            p.error("--initial is for DTI refinement or DIMOND-NODDI continuation")
        connect.train(args)
    else:
        if args.task == "noddi" and not args.initial:
            p.error(
                "--initial must point to the previous stage checkpoint or subject directory"
            )
        if len(args.subjects) > 1 and args.initial and args.initial.is_file():
            p.error(
                "Use a directory of subject-specific checkpoints for multiple subjects"
            )
        dimond.train(args)


if __name__ == "__main__":
    main()
