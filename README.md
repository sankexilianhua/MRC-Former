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

Selected qualitative results are shown below. Each pair shows the ground truth on the left and MRC-Former on the right.

<table align="center">
<tr>
<td align="center" width="60%"><img src="Figure/IP.png" width="100%" alt="Indian Pines ground truth and prediction"></td>
<td align="center" width="40%"><img src="Figure/PU.png" width="100%" alt="Pavia University ground truth and prediction"></td>
</tr>
<tr><td align="center"><sub>Indian Pines</sub></td><td align="center"><sub>Pavia University</sub></td></tr>
<tr><td colspan="2" align="center"><img src="Figure/HO.png" width="100%" alt="Houston 2013 ground truth and prediction"><br><sub>Houston 2013</sub></td></tr>
</table>

---

## Structure

```text
MRC-Former/
├── model.py           # MRCFormer and its network modules
├── train.py           # Training, evaluation and map export
├── Data/              # Dataset files used by train.py
│   └── ...
├── DateSet.py         # Zero-padded patches without random rotation
├── utils.py           # Data loaders, PCA, pixel splits and metrics
├── Figure/            # Architecture, module illustrations and classification maps
├── environment.yml    # Conda environment for Linux x86-64
├── requirements.txt   # Alternative pip installation
├── .gitignore
└── README.md
```

---

<a id="installation"></a>

## ⚙️ Installation

```bash
conda env create -f environment.yml
conda activate mrcformer
```

The code uses **Python 3.9.20**, **PyTorch 1.12.0** and **CUDA 11.3**.

---

## 🗂️ Data preparation

Place the files for your dataset directly in `Data/` at the repository root. If `../Test/datasets/` exists, the loader checks it first. Set `MRC_DATA_DIR` to select a specific folder.

| Dataset | Scene | Bands | Wavelength | Classes | Train / Test | Sensor |
|:--|:--|--:|:--|--:|--:|:--|
| **Indian Pines** | 145 × 145 | 200 | 400–2500 nm | 16 | 1,024 / 9,225 | AVIRIS |
| **Pavia University** | 610 × 340 | 103 | 430–860 nm | 9 | 427 / 42,349 | ROSIS |
| **Houston 2013** | 349 × 1905 | 144 | 380–1050 nm | 15 | 863 / 16,407 | CASI |

Train / Test counts use the default splits in [train.py](train.py). For Houston 2013, [utils.py](utils.py) merges `train_lab2.tif` and `val_lab2.tif` before splitting.

---

## 🚀 Training

Open the repository root as the working directory, select the `mrcformer` environment and click **Run** in [train.py](train.py). The equivalent terminal command takes no arguments.

```bash
python train.py
```

The default run uses Indian Pines on `cuda:1` (the second GPU visible to PyTorch). Make sure at least two GPUs are visible. To switch datasets, change `datasets = ["IP"]` in [train.py](train.py) to `["PU"]` or `["HO"]`.

### Key settings

The following settings are the defaults in [train.py](train.py).

| Dataset | Patch size | PCA components | Train / test |
|:--|:--:|:--:|:--:|
| Indian Pines (IP) | 11 × 11 | 30 | 10% / 90% |
| Pavia University (PU) | 11 × 11 | 20 | 1% / 99% |
| Houston 2013 (HO) | 9 × 9 | 20 | 5% / 95% |

Training uses Adam for 120 epochs with a batch size of 128, a learning rate of 10⁻³ and a weight decay of 10⁻⁶.

---

## 🔍 Evaluation

Testing runs automatically during training and again at the end. The script evaluates two checkpoints selected by minimum training loss, one from epochs 0–100 and one from the full run. It saves the following outputs in the working directory.

- `weight/` contains both checkpoints.
- The Excel workbook records OA, AA, κ × 100 and per-class accuracy. The default summary averages the two evaluations from a single training run.
- `img/` contains the ground truth, prediction and error maps. Predictions use the minimum-loss checkpoint from the full run. If a plot window opens, close it to finish saving the maps.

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

