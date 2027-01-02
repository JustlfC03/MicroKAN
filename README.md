# MicroKAN

MicroKAN estimates DTI and NODDI parameters from diffusion MRI. Connect and Plain use supervised training. DIMOND fits a separate model to each subject's diffusion signals.

## Setup

Run all commands from the repository root.

```bash
python -m pip install -r requirements.txt
```

DIMOND-KAN for DTI also requires g++ with C++17 and OpenMP support for patch matching.

## Models

Use the same model arguments with [train.py](train.py), [predict.py](predict.py) and [evaluate.py](evaluate.py).

| Training | Model | DTI | NODDI |
| --- | --- | --- | --- |
| Supervised | Connect-KAN | `connect dti --backbone kan` | `connect noddi --backbone kan` |
| Supervised | Connect-CNN | `connect dti --backbone cnn` | `connect noddi --backbone cnn` |
| Supervised | Plain-KAN | `plain dti --backbone kan` | `plain noddi --backbone kan` |
| Supervised | Plain-CNN | `plain dti --backbone cnn` | `plain noddi --backbone cnn` |
| Self-supervised | DIMOND-KAN | `dimond dti --backbone kan` | `dimond noddi --backbone kan` |
| Self-supervised | DIMOND-CNN | `dimond dti --backbone cnn` | `dimond noddi --backbone cnn` |

## Data

Set `--data` to the directory containing the subject folders. Each value passed to `--subjects` is a folder name. Braces below indicate separate files.

```text
<root>/<id>/
  diff/<id>_diff.nii.gz
  diff/<id>_diff_mask.nii.gz
  diff/<id>_diff.bval
  diff/<id>_diff.bvec
  aparc+aseg-diff/MASK_BRAIN_TISSUE.nii.gz
  dti/<id>_dti_{FA,MD,L1,RD,V1}.nii.gz
  diff-Gt-matlab/<id>noddiparameters_{fiso,ficvf,odi}.nii
```

| Task | Volumes selected in acquisition order | Input channels |
| --- | --- | --- |
| DTI | First b0 and first 6 directions at b = 1000 s/mm² | 7 |
| NODDI | First 3 b0 volumes and first 15 directions per shell at b = 1000, 2000 and 3000 s/mm² | 48 |

Supervised training and evaluation use task-specific reference maps. Connect-KAN DTI training also uses the tissue mask. DIMOND training and prediction require only the files in `diff/`.

## Supervised example

Replace the example IDs with separate training and test subjects.

```bash
python train.py connect dti --backbone kan --data /path/to/data --subjects train01 train02
python predict.py connect dti --backbone kan --data /path/to/data --subjects test01
python evaluate.py connect dti --backbone kan --data /path/to/data --subjects test01
```

## Self-supervised example

Use the same subject IDs for fitting, prediction and evaluation.

```bash
python train.py dimond noddi --backbone cnn --data /path/to/data --subjects test01
python predict.py dimond noddi --backbone cnn --data /path/to/data --subjects test01
python evaluate.py dimond noddi --backbone cnn --data /path/to/data --subjects test01
```

## Training defaults

| Model | DTI | NODDI |
| --- | --- | --- |
| Connect-KAN | 100 epochs + 18 refinement epochs | 180 epochs |
| Connect-CNN | 100 epochs | 100 epochs |
| Plain-KAN and Plain-CNN | 100 epochs | 100 epochs |
| DIMOND-KAN | 6,000 steps + 2,400 refinement steps | 19,980 steps + 19,980 refinement steps |
| DIMOND-CNN | 20,820 steps | 20,000 steps |

Use `--epochs` for supervised training and `--steps` for DIMOND. For two-stage runs, set `--refine-epochs` or `--refine-steps` to change the second stage. Passing `--initial` to a two-stage model starts refinement from the supplied checkpoint.

DIMOND-KAN NODDI selects the first-stage checkpoint by mean signal reconstruction loss. DIMOND-CNN DTI selects a checkpoint by reconstruction loss on shuffled blocks and averages 20 dropout passes at inference.

## Outputs

Training writes checkpoints to `checkpoints/`. Prediction writes NIfTI maps to `predictions/` under the model, task and subject ID. Evaluation writes a subject-level `metrics.csv` in the model and task directory. Use `--checkpoints` and `--output` to keep separate runs.

| Evaluation | Metrics | Mask |
| --- | --- | --- |
| Supervised DTI | FA, MD, AD, RD | Brain tissue |
| DIMOND DTI | FA, MD, AD | Brain tissue |
| DIMOND DTI | V1 angular error (degrees) | Brain tissue where both estimated and reference V1 vectors are finite and nonzero |
| NODDI | fiso, fic, ODI | Brain |

For Tables 3 and S4, use the same brain tissue mask for all methods. The V1 error is the angle in degrees between the two axes, computed as `arccos(|u · v| / (‖u‖ ‖v‖))`. Opposite vectors give 0° and perpendicular vectors give 90°. The evaluator excludes invalid pairs before averaging within each subject. If a subject has no valid pairs, evaluation stops with an error.

Table 3 reports the mean and sample standard deviation of the 10 subject-level errors, weighting each subject equally. Percentage decreases use the unrounded group means relative to six-direction FSL.

[paired.py](paired.py) computes paired comparisons against Connect-KAN from a combined CSV with one row per subject and metric and one MAE column per method.

## Acknowledgments

The supervised and self-supervised implementations build on [DeepDTI](https://github.com/qiyuantian/DeepDTI) and [DIMOND](https://github.com/Lthinker/DIMOND), respectively.

[MIT License](LICENSE)
