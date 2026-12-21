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

### 1. Symmetric Rotation-Invariant Encoding (SRIE)

The same land cover can appear in different orientations in remote sensing images. In the paper, SRIE uses the target pixel as a fixed reference so that a quarter turn of the patch leaves the spatial encoding unchanged. This symmetry helps self-attention recognize spatial patterns across orientations with fewer learned positional parameters.

<div align="center">
<img src="Figure/SRIE.png" width="68%" alt="Axial symmetry and rotation around the target pixel">
<br>
<sub><b>Figure 2.</b> Axial and rotational symmetry in the spatial encoding.</sub>
</div>

### 2. Center-Preserving Symmetric Pooling (CPSP)

In hyperspectral classification, the label belongs to the center pixel. Pooling it with neighbors from a different class can distort its spectral signature. The paper proposes CPSP to preserve the center pixel while aggregating the surrounding context symmetrically. This keeps the target spatially aligned across scales.

<div align="center">
<img src="Figure/CPSP.png" width="68%" alt="The center pixel and the surrounding pooling regions">
<br>
<sub><b>Figure 3.</b> Symmetric pooling around the target pixel. The numbers indicate how many input pixels contribute to each output.</sub>
</div>

---

<a id="results"></a>

## 📊 Results

### Classification accuracy

| Dataset | OA (%) | AA (%) | κ × 100 |
|:--|--:|--:|--:|
| Indian Pines (IP) | **99.17 ± 0.24** | 98.36 ± 0.50 | 99.05 ± 0.28 |
| Pavia University (PU) | **98.75 ± 0.10** | 97.59 ± 0.24 | 98.34 ± 0.13 |
| Houston 2013 (HO) | **98.89 ± 0.03** | 99.04 ± 0.01 | 98.80 ± 0.03 |

### Ablation study

| SRIEA | CPSP | IP | PU | HO |
|:--:|:--:|--:|--:|--:|
| × | × | 98.69 | 98.46 | 98.17 |
| ✓ | × | 98.79 | 98.52 | 98.24 |
| × | ✓ | 99.11 | 98.68 | 98.34 |
| ✓ | ✓ | **99.17** | **98.75** | **98.89** |

### Qualitative results

We show a selection of the qualitative results from Figures 6–8 of the paper. Each pair shows the ground truth on the left and MRC-Former on the right.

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

```bash
conda env create -f environment.yml
conda activate mrcformer
```

The environment uses **Python 3.9.20**, **PyTorch 1.12.0** and **CUDA 11.3** on Linux. For an existing Python 3.9 environment, run `python -m pip install -r requirements.txt`.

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

| Dataset | ID | Classes | Patch size | PCA components | Train / test |
|:--|:--:|--:|:--:|--:|:--:|
| Indian Pines | IP | 16 | 11 × 11 | 30 | 5% / 95% |
| Pavia University | PU | 9 | 11 × 11 | 20 | 2% / 98% |
| Houston 2013 | HO | 15 | 9 × 9 | 20 | 5% / 95% |

The splits follow Section IV-A. For Indian Pines, Table I lists 1,024 training pixels (about 10%). Use `--test_ratio 0.90` to match that count.

PCA is fitted to the full scene. The split is stratified by class and excludes background pixels. For Houston 2013, the two label maps are merged before splitting.

---

## 🚀 Training

### Key settings

| Setting | Paper configuration |
|:--|:--|
| Embedding dimension / attention heads | 64 / 2 |
| Loss | Cross-entropy |
| Optimizer | Adam |
| Initial learning rate (`--learning_rate`) | 1 × 10⁻³ |
| Weight decay (`--weight_decay`) | 1 × 10⁻⁶ |
| Epochs (`--epochs`) | 120 |
| Independent random splits (`--runs`) | 10 |

The commands below use the dataset settings above. They disable random rotations for the main experiment. Table VII evaluates rotations separately.

```bash
python train.py --dataset IP --flag_test train --patches 11 --K 30 --test_ratio 0.95 --rotation off --runs 10
python train.py --dataset PU --flag_test train --patches 11 --K 20 --test_ratio 0.98 --rotation off --runs 10
python train.py --dataset HO --flag_test train --patches 9 --K 20 --test_ratio 0.95 --rotation off --runs 10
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
python train.py --dataset IP --flag_test test --test_ratio 0.95 --rotation off --runs 10
python train.py --dataset PU --flag_test test --test_ratio 0.98 --rotation off --runs 10
python train.py --dataset HO --flag_test test --test_ratio 0.95 --rotation off --runs 10
```

Use the same input files, preprocessing, rotation mode and split settings as in training. PCA is recomputed, so use the same software environment. Supply the path to a raw `FusionVITx` state dictionary with `--checkpoint`.

> **Checkpoint safety.** Only load files you trust. PyTorch 1.12 uses pickle for checkpoint loading. The script requests `weights_only=True` on versions that support it.

```bash
python train.py --dataset IP --flag_test test --test_ratio 0.95 --rotation off --checkpoint log/IP/seed_42/early.pt --save_map
```

`--save_map` writes the ground truth, prediction and correctness images under `prediction map/<dataset>/seed_<seed>/`. These maps cover all labeled pixels, including training pixels. Metrics use only held-out pixels. With `--rotation both`, map generation samples fresh rotations.

---

## 📐 Metrics

| Metric | Definition |
|:--|:--|
| OA | Correct test predictions divided by the total number of test pixels. |
| AA | Mean recall across classes. |
| κ × 100 | Cohen's kappa multiplied by 100. |

---

## 📝 Citation

```bibtex
@ARTICLE{11619554,
  author={Weng, Qian and Li, Zhaocheng and Pan, Zengying and Huang, Xiansheng and Lin, Jiawen},
  journal={IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing}, 
  title={MRC-Former: A Multiscale Rotation-Invariant and Center-Preserving Transformer for Hyperspectral Image Classification}, 
  year={2026},
  volume={19},
  number={},
  pages={26129-26139},
  keywords={Modeling;Hyperspectral imaging;Image classification;Transformers;Remote sensing;Educational institutions;Computers;Training;Pixel;IP networks;Center-preserving;hyperspectral images (HSI);multiscale feature extraction;rotation invariance;transformer},
  doi={10.1109/JSTARS.2026.3716580}}
```

## 🙏 Acknowledgements

We thank the providers of Indian Pines, Pavia University and Houston 2013.

