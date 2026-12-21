<div align="center">

# MRC-Former : A Multi-Scale Rotation-Invariant and Center-Preserving Transformer for Hyperspectral Image Classification

**Qian Weng** · **Zhaocheng Li** · **Zengying Pan** · **Xiansheng Huang** · **Jiawen Lin**

[![Python](https://img.shields.io/badge/Python-3.9.20-3776AB.svg?logo=python&logoColor=white)](#installation)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.12.0-EE4C2C.svg?logo=pytorch&logoColor=white)](#installation)
[![CUDA](https://img.shields.io/badge/CUDA-11.3-76B900.svg?logo=nvidia&logoColor=white)](#installation)
[![Results](https://img.shields.io/badge/Results-IP%20%7C%20PU%20%7C%20HO-24796B.svg)](#results)

PyTorch implementation of MRC-Former: A Multi-Scale Rotation-Invariant and Center-Preserving Transformer for Hyperspectral Image Classification.

</div>

---

## 📖 Overview

A hyperspectral patch contains many spectra, but its label belongs to the center pixel. MRC-Former uses the surrounding pixels to provide context while tracking the target through spatial downsampling. The paper introduces two modules for this task.

- **Symmetric Rotation-Invariant Encoding-based Attention (SRIEA)** uses a spatial encoding centered on the target pixel and lightweight self-attention with shared keys and values.
- **Center-Preserving Symmetric Pooling (CPSP)** reduces an odd-sized feature grid to a smaller odd-sized grid. The paper describes separate pooling regions for the center, the central cross and the periphery.

<div align="center">
<img src="Figure/MRC-Former.png" alt="MRC-Former architecture with PCA, hybrid convolution, SRIEA, CPSP and classification head" width="100%">
<br>
<sub><b>Figure 1.</b> The overall architecture of the proposed MRC-Former. The framework integrates PCA for dimensionality reduction, hybrid convolutions for initial
feature embedding, and stacked stages of SRIEA and CPSP modules to construct a rotation-invariant and center-preserving multi-scale feature pyramid.</sub>
</div>

---

## ✨ Highlights

- **Proposes** a Symmetric Rotation-Invariant Encoding-based Attention (SRIEA) mechanism that embeds rotation-invariant spatial priors into self-attention via symmetric encoding expansion, enhancing orientation robustness while reducing parameter redundancy.

- **Introduces** a Center-Preserving Symmetric Pooling (CPSP) strategy that explicitly retains the central pixel during downsampling, preserving spectral fidelity and mitigating spatial–spectral misalignment in multi-scale feature extraction.

- **Develops** MRC-Former, a lightweight multi-scale rotation-invariant and center-preserving Transformer that achieves 99.17% overall accuracy on Indian Pines with a 48% reduction in parameters and lower FLOPs compared with state-of-the-art methods.

---

## 🧠 Method

### Components

| Module | Location | Role |
|:--|:--|:--|
| `FusionVITx` → `FusionVIT` | [model.py](model.py) | Build the classifier used by the training script. |
| `PreCNN` | [model.py](model.py) | Embed a batch of PCA patches of shape `[B, K, P, P]`. |
| `VITBlock` · `LSGAttention` · `Mlp` | [model.py](model.py) | Add the spatial encoding, mix tokens and apply the residual updates. |
| `PoolingCenterTrans` · `CenterPooling2` | [model.py](model.py) | Reshape tokens to a grid, expand center rows and columns, pool and flatten. |
| `VITBranch` | [model.py](model.py) | Project the features to tokens, run attention and pooling, then apply global average pooling and a linear classifier. |

<table align="center">
<tr>
<td width="50%" align="center"><img src="Figure/SRIE.png" width="100%" alt="Axial and rotational expansion of the position encoding"></td>
<td width="50%" align="center"><img src="Figure/CPSP.png" width="100%" alt="Pooling regions around the center pixel"></td>
</tr>
<tr>
<td align="center"><sub><b>Figure 2.</b> Encoding construction in the paper.</sub></td>
<td align="center"><sub><b>Figure 3.</b> Center and peripheral pooling regions.</sub></td>
</tr>
</table>

### Default configuration

| Setting | Value |
|:--|:--|
| Embedding dimension / heads / MLP hidden dimension | 64 / 2 / 12 |
| Position mode | `is_pos=2` |
| Pooling path | `is_cnn=1`, `pool=1`, `depth=2` |
| Dropout / stochastic depth | 0.2 / 0.2 |
| Loss | Cross-entropy |
| Optimizer | Adam, learning rate 0.001, weight decay 0.000001 |

**Source correspondence.** `model.py` retains the `FusionVITx` factory and parameter names from `FSpaReshapeViT_copy_ryson.py`. The selected forward path calls `layers1`, then `poolingup1`, then global pooling and the classifier. The second attention block remains registered for checkpoint compatibility and is inactive on this path.

<details>
<summary>Implementation details for comparing the code with the paper</summary>

- The position code transposes a learned quadrant and reflects it along both axes. It does not explicitly tie both sides of the quadrant diagonal as in Fig. 2.
- The original pooling indices are preserved. For a 9 × 9 input the middle output equals the input center. For 11 × 11 it averages rows 4–5 and columns 4–5 using zero-based indices. This differs from the isolated center illustrated in Fig. 4.
- Table VIII reports 0.08 M parameters and 11.30 M FLOPs. Counting all registered parameters also includes inactive layers.

</details>

---

<a id="results"></a>

## 📊 Results

### Classification accuracy

Tables II–IV report the mean and standard deviation over ten random splits. These figures are transcribed from the paper. The release has not been benchmarked independently.

| Dataset | OA (%) | AA (%) | κ × 100 |
|:--|--:|--:|--:|
| Indian Pines (IP) | **99.17 ± 0.24** | 98.36 ± 0.50 | 99.05 ± 0.28 |
| Pavia University (PU) | **98.75 ± 0.10** | 97.59 ± 0.24 | 98.34 ± 0.13 |
| Houston 2013 (HO) | **98.89 ± 0.03** | 99.04 ± 0.01 | 98.80 ± 0.03 |

### Ablation study

Overall accuracy (%) from Table V. A check mark indicates that the module is enabled.

| SRIEA | CPSP | IP | PU | HO |
|:--:|:--:|--:|--:|--:|
| × | × | 98.69 | 98.46 | 98.17 |
| ✓ | × | 98.79 | 98.52 | 98.24 |
| × | ✓ | 99.11 | 98.68 | 98.34 |
| ✓ | ✓ | **99.17** | **98.75** | **98.89** |

### Qualitative results

Each pair shows the ground truth on the left and MRC-Former on the right. Panels (a) and (h) are cropped from Figures 6–8.

<table align="center">
<tr>
<td align="center" width="60%"><img src="Figure/IP.png" width="100%" alt="Indian Pines ground truth and prediction"></td>
<td align="center" width="40%"><img src="Figure/PU.png" width="100%" alt="Pavia University ground truth and prediction"></td>
</tr>
<tr><td align="center"><sub>Indian Pines</sub></td><td align="center"><sub>Pavia University</sub></td></tr>
<tr><td colspan="2" align="center"><img src="Figure/HO.png" width="100%" alt="Houston 2013 ground truth and prediction"><br><sub>Houston 2013</sub></td></tr>
</table>

---

## 📁 Repository structure

```text
MRC-Former/
├── model.py           # FusionVITx and its network modules
├── train.py           # Training, evaluation and map export
├── DateSet.py         # IndexDS, zero padding and random rotations
├── utils.py           # Data loaders, PCA, pixel splits and metrics
├── Figure/            # Architecture, module illustrations and classification maps
├── environment.yml    # Conda environment for Linux x86-64
├── requirements.txt   # Alternative pip installation
├── .gitignore
└── README.md
```

The training entry point is adapted from `Train_SPA_main_ryson.py`. It imports only `FusionVITx` and uses PyTorch's built-in cross-entropy loss.

---

<a id="installation"></a>

## ⚙️ Installation

### Server environment

The following versions come from the server export. The environment files pin the packages used by this project. Transitive dependencies may vary.

| Component | Version or hardware |
|:--|:--|
| Platform | Linux x86-64 |
| Python | 3.9.20 |
| PyTorch / torchvision | 1.12.0 / 0.13.0 |
| PyTorch CUDA build / cuDNN | 11.3 / 8.3.2 |
| Conda CUDA toolkit | 11.3.1 |
| NVIDIA driver | 530.30.02 |
| GPUs | 2 × GeForce RTX 2080 SUPER, 8 GiB each |

The driver reports CUDA 12.1 compatibility in `nvidia-smi`. PyTorch uses its CUDA 11.3 build. The script selects a single GPU by default. Use `--device cuda:1` for the second GPU or `--device cpu` for CPU execution.

### Conda (recommended)

Run these commands from the repository root.

```bash
conda env create -f environment.yml
conda activate mrcformer
python -m pip check
```

### Pip alternative

In a separate Python 3.9 environment on Linux x86-64, install the CUDA 11.3 wheels and project dependencies in one step.

```bash
python -m pip install -r requirements.txt
python -m pip check
```

### Check the installation

```bash
python -c "import torch, torchvision, timm, einops, scipy, sklearn, tifffile, spectral, PIL, tqdm; print(torch.__version__, torch.version.cuda, torch.backends.cudnn.version(), torch.cuda.is_available())"
```

The server reported PyTorch `1.12.0`, CUDA `11.3` and cuDNN `8302`. The pip build may include a `+cu113` suffix. The last value indicates whether PyTorch can access a GPU.

---

## 🗂️ Data preparation

Place the files for the chosen scene under `Data/` or pass their directory with `--data_dir`. The datasets and pretrained weights are not bundled.

```text
Data/
├── Indian_pines_corrected.mat    # indian_pines_corrected
├── Indian_pines_gt.mat           # indian_pines_gt
├── PaviaU.mat                    # paviaU
├── PaviaU_gt.mat                 # paviaU_gt
├── Houston2013_AHSI.tif
├── train_lab2.tif
└── val_lab2.tif
```

| Dataset | Classes | Patch | PCA bands | Training script train / test | Table I train / test |
|:--|--:|:--:|--:|:--:|:--:|
| IP | 16 | 11 × 11 | 30 | 10% / 90% | 1,024 / 9,225 |
| PU | 9 | 11 × 11 | 20 | 1% / 99% | 855 / 41,921 |
| HO | 15 | 9 × 9 | 20 | 5% / 95% | 710 / 13,492 |

**Split conventions.** The defaults follow the training script. The paper text describes 5% training on IP, while Table I corresponds to approximately 10%. For PU, Table I uses 2% training. To select these alternatives, use `--dataset IP --test_ratio 0.95` or `--dataset PU --test_ratio 0.98`.

For HO the loader merges the two label rasters before stratification, with nonzero `train_lab2.tif` pixels taking precedence. The total labeled count depends on these rasters. Check it against Table I when comparing results.

PCA with whitening is fitted to the entire scene before splitting. Pixel centers with label 0 are excluded. Stratification separates pixel centers, so neighboring training and test patches may overlap.

---

## 🚀 Training

```bash
python train.py --dataset IP --flag_test train --patches 11 --K 30 --batch_size 128 --epoches 120 --seed 42
python train.py --dataset PU --flag_test train
python train.py --dataset HO --flag_test train
```

| Argument | Default | Meaning |
|:--|:--|:--|
| `--runs` | 1 | Number of consecutive split seeds. Use 10 for ten splits. |
| `--seed` / `--pca_seed` | 42 / 42 | First split seed and shared PCA seed. |
| `--patches` / `--K` | Dataset preset | Odd spatial patch size and number of PCA components. |
| `--test_ratio` | Dataset preset | Fraction of labeled pixels held out. |
| `--rotation` | `both` | Original random 90°, 180° or 270° rotations on both splits. Choose `train` for training only or `off` to disable rotations. |
| `--learning_rate` / `--weight_decay` | 0.001 / 0.000001 | Adam settings. |
| `--log_dir` | `log` | Output directory. Use a different directory to keep runs with the same split seed separate. |

For ten PU splits at the Table I ratio, use a dedicated output directory.

```bash
python train.py --dataset PU --test_ratio 0.98 --runs 10 --log_dir log/pu_2pct
```

### Outputs

```text
log/IP/seed_42/
├── best.pt        # Lowest mean training loss across all epochs
├── early.pt       # Lowest mean training loss through zero-based epoch 100
├── config.json    # Model input, split, rotation and optimizer settings
└── metrics.json   # Test metrics for best.pt and the confusion matrix
```

Training evaluates the best training-loss checkpoint once per split. The summary groups one score per split. The early checkpoint is available for separate evaluation.

---

## 🔍 Evaluation

```bash
python train.py --dataset IP --flag_test test --save_map
python train.py --dataset PU --flag_test test --test_ratio 0.98 --runs 10 --log_dir log/pu_2pct
```

Use the same input files, preprocessing, rotation mode and split settings as in training. PCA is recomputed, so use the same software environment. Supply the path to a raw `FusionVITx` state dictionary with `--checkpoint`.

> **Checkpoint safety.** Only load files you trust. PyTorch 1.12 uses pickle for checkpoint loading. The script requests `weights_only=True` on versions that support it.

```bash
python train.py --dataset IP --flag_test test --checkpoint log/IP/seed_42/early.pt
```

`--save_map` writes the ground truth, prediction and correctness images under `prediction map/<dataset>/seed_<seed>/`. These maps cover all labeled pixels, including training pixels. Metrics use only held-out pixels. With `--rotation both`, map generation samples fresh rotations.

---

## 📐 Metrics

| Metric | Definition |
|:--|:--|
| OA | Correct test predictions divided by the total number of test pixels. |
| AA | Mean recall across classes. |
| κ × 100 | Cohen's kappa multiplied by 100. |

Rows in the confusion matrix are ground-truth classes and columns are predictions. The JSON file stores OA, AA and per-class recall as percentages.

---

## 📝 Citation

```bibtex
@misc{weng_mrcformer,
  title  = {{MRC-Former}: A Multi-Scale Rotation-Invariant and Center-Preserving Transformer for Hyperspectral Image Classification},
  author = {Weng, Qian and Li, Zhaocheng and Pan, Zengying and Huang, Xiansheng and Lin, Jiawen}
}
```

## 🙏 Acknowledgements

We thank the providers of Indian Pines, Pavia University and Houston 2013. The original model source credits [vit-pytorch](https://github.com/lucidrains/vit-pytorch). The implementation uses [timm](https://github.com/huggingface/pytorch-image-models) and [einops](https://github.com/arogozhnikov/einops).

## 📬 Contact

For code questions, please open a GitHub issue with the dataset name, command and software versions. The corresponding author of the paper is **Jiawen Lin**.
