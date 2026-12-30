from pathlib import Path

import connect
import dimond
import supervised
from data import checkpoint, diffusion, load_weights, parser, run_folder, save_maps
from model import build_model


def main():
    p = parser()
    p.add_argument("--output", type=Path, default=Path("predictions"))
    args = p.parse_args()
    model = build_model(args).to(args.device).eval()
    if args.method == "dimond":
        predict = dimond.predict
    else:
        load_weights(model, checkpoint(args))
        predict = (
            connect.predict
            if args.backbone == "kan" and args.method == "connect"
            else supervised.predict
        )
    for subject in args.subjects:
        if args.method == "dimond":
            load_weights(model, checkpoint(args, subject))
        raw, mask, affine, _, _ = diffusion(args.data / subject, args.task)
        result = predict(model, raw, mask, args.device)
        save_maps(run_folder(args.output, args) / subject, result, affine)


if __name__ == "__main__":
    main()
