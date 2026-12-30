from pathlib import Path

import connect
import dimond
from data import checkpoint, diffusion, load_weights, parser, save_maps
from model import MicroKAN


def main():
    p = parser()
    p.add_argument("--output", type=Path, default=Path("predictions"))
    args = p.parse_args()
    model = MicroKAN(args.method, args.task).to(args.device).eval()
    predict = dimond.predict if args.method == "dimond" else connect.predict
    if args.method == "connect":
        load_weights(model, checkpoint(args))
    for subject in args.subjects:
        if args.method == "dimond":
            load_weights(model, checkpoint(args, subject))
        raw, mask, affine, _, _ = diffusion(args.data / subject, args.task)
        result = predict(model, raw, mask, args.device)
        save_maps(args.output / args.method / args.task / subject, result, affine)


if __name__ == "__main__":
    main()
