# MicroKAN

## Training, prediction and evaluation

Use [MicroKAN/](MicroKAN/) for all twelve combinations. Each cell gives the first two arguments to `train.py`, `predict.py` and `evaluate.py`, followed by the backbone option.

| Learning | Model | DTI | NODDI |
| --- | --- | --- | --- |
| Supervised | Connect-CNN | `connect dti --backbone cnn` | `connect noddi --backbone cnn` |
| Supervised | Connect-KAN | `connect dti --backbone kan` | `connect noddi --backbone kan` |
| Self-supervised | DIMOND-CNN | `dimond dti --backbone cnn` | `dimond noddi --backbone cnn` |
| Self-supervised | DIMOND-KAN | `dimond dti --backbone kan` | `dimond noddi --backbone kan` |
| Supervised | Plain-CNN | `plain dti --backbone cnn` | `plain noddi --backbone cnn` |
| Supervised | Plain-KAN | `plain dti --backbone kan` | `plain noddi --backbone kan` |

### Setup

```bash
cd MicroKAN
python -m pip install -r requirements.txt
```

DIMOND-KAN DTI uses g++ with C++17 and OpenMP for patch matching.

### Supervised example

Replace the example subject IDs with directory names under the data root. Use separate training and test subjects.

```bash
python train.py connect dti --backbone kan --data /path/to/data --subjects train01 train02
python predict.py connect dti --backbone kan --data /path/to/data --subjects test01
python evaluate.py connect dti --backbone kan --data /path/to/data --subjects test01
```

### Self-supervised example

DIMOND fits a separate model for each subject from diffusion signals. Use the same subject IDs for all three commands.

```bash
python train.py dimond noddi --backbone cnn --data /path/to/data --subjects test01
python predict.py dimond noddi --backbone cnn --data /path/to/data --subjects test01
python evaluate.py dimond noddi --backbone cnn --data /path/to/data --subjects test01
```

### Inputs and outputs

DTI uses one b0 and six diffusion volumes at b = 1000 s/mm². NODDI uses three b0 volumes and the first 15 directions per shell at b = 1000, 2000 and 3000 s/mm².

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

Reference maps are used for supervised training and evaluation. DTI evaluation uses the tissue mask, intersected with the brain mask for DIMOND. NODDI evaluation uses the brain mask. V1 is used for DIMOND DTI evaluation.

Checkpoints go to `checkpoints/`. NIfTI maps and subject-level `metrics.csv` files go to `predictions/`. Each model and task has its own directory. Use `--checkpoints` and `--output` to separate runs of the same model.

### Training stages

- Connect-KAN DTI runs 100 epochs followed by 18 refinement epochs. Connect-KAN NODDI runs 180 epochs.
- DIMOND-KAN DTI runs 6,000 steps followed by 2,400 refinement steps. DIMOND-KAN NODDI selects a checkpoint by signal reconstruction loss during the first 19,980 steps and continues for 19,980 steps.
- DIMOND-CNN DTI runs 20,820 updates and selects a checkpoint by reconstruction loss on shuffled blocks. Inference averages 20 dropout passes. DIMOND-CNN NODDI runs 20,000 updates.

Use `--initial` to supply a checkpoint. For two-stage KAN models this starts refinement directly. Set `--epochs` and `--refine-epochs` for supervised stages, or `--steps` and `--refine-steps` for DIMOND stages.

<details>
<summary>Earlier implementation in the repository root</summary>

### Supervised learning architecture:
![supervised](img/supervised.png)
(a) Overview of the supervised learning pipeline illustrates the workflow from diffusion-weighted MRI images to microstructural metric maps. (b) Mathematical formulation of the Conv-KAN operation, detailing the nonlinear convolutional mechanism based on spline activations. (c) Detailed depiction of the network architecture, contrasting the Plain-KAN structure for comparison with the Connect-KAN architecture, which incorporates skip connections to effectively enhance feature propagation and preserve spatial information without the use of pooling operations.

#### Self-Supervised learning architecture:
![self-supervised](img/self-supervised.png)
The self-supervised learning framework DIMOND-KAN extends the Connect-KAN architecture to settings without external data and reference data for training. The model leverages inherent diffusion MRI signal relationships, avoiding explicit reliance on reference microstructural property maps and facilitating accurate microstructure estimation through self-supervision.


## 1. Requirements
Clone this repository and navigate to it in your terminal. Then run:
```
pip install -r requirements.txt
```

## 2. Data Preparation
### **(1) Data source:**
Pre-processed diffusion MRI data from the Human Connectome Project (HCP) WU-Minn-Ox Consortium public database (https://www.humanconnectome.org) were utilized in this study.

### **(2) Tips for DWI pre-processing:**
- Follow the conventional DWI pre-processing pipeline (e.g., [HCP](https://www.humanconnectome.org), [MGH-CDMD](https://doi.org/10.1038/s41597-021-01092-6)).

- Conduct DWI bias correct using the **[dwibiascorrect](https://mrtrix.readthedocs.io/en/dev/reference/commands/dwibiascorrect.html)** function of MRtrix. Recommend to use MRtrix's **[docker image](https://mrtrix.readthedocs.io/en/dev/installation/using_containers.html)**.
```
# Note that the bias map of a single channel is directly multiplied onto each channel of the image,
# effectively scaling each channel uniformly without altering the diffusion model parameters. 

dwibiascorrect ants mwu100307_diff.nii.gz mwu100307_diff_biascorrect.nii.gz -fslgrad mwu100307_diff.bvec mwu100307_diff.bval -mask mwu100307_diff_mask.nii.gz -bias mwu100307_diff_bias.nii.gz
```

## 3. Training
- To train our model (DTI) in the paper, run this command:
```
python train_dti.py
```

- To train our model (NODDI) in the paper, run this command:
```
python train_noddi.py
```

## 4. Evaluation
- To evaluate our model (DTI) in the paper, run this command:
```
python test_dti.py
```

- To evaluate our model (NODDI) in the paper, run this command:
```
python test_noddi.py
```

## 5. Metric Calculation
- To calculate the DTI metric, run this command:
```
python pydti_dti.py
```

- To calculate the NODDI metric, run this command:
```
python pydti_noddi.py
```

## 6. References
- Our Supervised learning architecture codebase is modified based on [DeepDTI](https://github.com/qiyuantian/DeepDTI).

- Our Self-Supervised learning architecture codebase is modified based on [DIMOND](https://github.com/Lthinker/DIMOND).

## 7. Citation
```

```

</details>
