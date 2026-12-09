<div align="center">

<img src="https://img.shields.io/badge/NeurIPS-2025-blue?style=flat-square&logo=academia" />
<img src="https://img.shields.io/badge/Python-3.7+-3776AB?style=flat-square&logo=python&logoColor=white" />
<img src="https://img.shields.io/badge/PyTorch-1.7.1-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" />
<img src="https://img.shields.io/badge/License-MIT-green?style=flat-square" />

<br/><br/>

# 🔗 GTRANS

### **Transfer Learning on Edge Connecting Probability**
### **Estimation Under Graphon Model**

<br/>

*Yuyao Wang · Yu-Hung Cheng · Debarghya Mukherjee · Huimin Cheng*

*Boston University*

<br/>

[![Paper](https://img.shields.io/badge/📄_Paper-NeurIPS_2025-blue?style=for-the-badge)](https://arxiv.org/abs/2510.05527)
[![Code](https://img.shields.io/badge/💻_Code-GitHub-black?style=for-the-badge)](https://github.com/olivia3395/GTrans)
[![Poster](https://img.shields.io/badge/🖼️_Poster-PDF-orange?style=for-the-badge)](neurips_poster.pdf)
[![Hugging Face](https://img.shields.io/badge/🤗_Hugging_Face-Collection-FFD21E?style=for-the-badge)](https://huggingface.co/collections/yuyaow/gtrans-neurips-2025-6b18c5459b2b8cd8e2de28a6)

</div>



## 🔍 Overview

Graphon models provide a flexible nonparametric framework for estimating **latent edge connection probabilities** in networks. However, estimation quality degrades sharply when the target graph is small — a common situation in practice (e.g., protein graphs averaging only 25 nodes).

**GTRANS** addresses this by transferring structural knowledge from a larger, related source graph, using **Gromov-Wasserstein Optimal Transport** for alignment and an **adaptive debiasing mechanism** to prevent negative transfer.

<br/>

<div align="center">

| Challenge | GTRANS's Solution |
|:---|:---|
| Target graph is too small for accurate estimation | Transfer structural patterns from a large source graph |
| Node correspondences are unknown | Gromov-Wasserstein OT alignment (no labels needed) |
| Source and target may differ significantly | Adaptive debiasing via residual smoothing |
| Raw adjacency matrices are noisy | Neighborhood smoothing before OT alignment |

</div>



## 🏗️ Method: Three-Step Pipeline

<div align="center">
<img src="assets/gtrans_workflow.png" width="85%" alt="GTRANS Workflow"/>
<br/><sub><b>Figure 1:</b> GTRANS workflow. Initial estimates from source and target networks are aligned via Gromov-Wasserstein OT. If source-target distance d < δ, the smoothed transferred estimate is returned directly. Otherwise, an adaptive debiasing step recovers target-specific structure.</sub>
</div>

<br/>

### Step 1 · Initial Graphon Estimation

Apply **neighborhood smoothing (NS)** to both graphs to obtain denoised probability matrices $\hat{P}^{\text{ini}}_s$ and $\hat{P}^{\text{ini}}_t$. This removes Bernoulli noise before computing the transport plan, which dramatically improves alignment quality:

<div align="center">
<img src="assets/alignment_comparison.png" width="60%" alt="Alignment Comparison"/>
<br/><sub><b>Figure 2:</b> Alignment matrices using (a) raw adjacency, (b) initial graphon estimates, and (c) oracle true probabilities. Smoothed inputs closely recover the ground-truth alignment.</sub>
</div>

### Step 2 · Gromov-Wasserstein Transfer

Compute the GW transport plan $\hat{\pi} \in [0,1]^{n_s \times n_t}$ between $\hat{P}^{\text{ini}}_s$ and $\hat{P}^{\text{ini}}_t$, then project the source graphon into the target domain:

$$\hat{P}^{\text{trans}}_t = \tilde{\pi}^\top \hat{P}^{\text{ini}}_s \, \tilde{\pi}$$

A second round of neighborhood smoothing refines the transferred estimate to $\hat{P}^{\text{trans2}}_t$.

### Step 3 · Adaptive Debiasing

When the GW distance $d > \delta$ (significant domain shift), compute the residual:

$$\mathbf{R}_t = \hat{P}^{\text{ini}}_t - \hat{P}^{\text{trans2}}_t$$

Smooth $\mathbf{R}_t$ to extract target-specific structure while filtering noise, then combine:

$$\hat{P}_t = \hat{P}^{\text{trans2}}_t + \hat{P}^{\text{res}}_t$$

Both **GW** (sharper, preferred for smaller graphs) and **entropic GW (EGW)** (faster, preferred for large source graphs) are supported.




## 📊 Results

### Graphon Estimation (Simulation)

<div align="center">
<img src="assets/mse_curves.png" width="85%" alt="MSE vs Source Size"/>
<br/><sub><b>Figure 3:</b> MSE as source network size increases from 100–1000 nodes across 10 graphon types. GTRANS-GW (red) and GTRANS-EGW (pink) consistently decrease with more source data; target-only methods (NS/USVT/ICE/SAS) remain flat.</sub>
</div>

<br/>

<div align="center">
<img src="assets/visual_transfer.png" width="80%" alt="Visual Transfer"/>
<br/><sub><b>Figure 4:</b> Visual comparison of graphon estimates: (a) noisy target-only, (b) same-graphon transfer (8→8), (c) cross-graphon transfer (7→8). GTRANS recovers smooth structure even across different graphon types.</sub>
</div>

### Graph Classification (Real Data)

<div align="center">

| Source | Target | GTRANS-GW | GTRANS-EGW | NS | USVT | SAS | ICE |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| Reddit-B | IMDB-B | 76.30 ± 2.35 | **76.80 ± 1.52** | 72.90 ± 2.10 | 73.85 ± 2.40 | 74.25 ± 1.93 | 74.30 ± 2.16 |
| COLLAB | IMDB-B | 76.25 ± 2.06 | **77.50 ± 2.13** | 72.90 ± 2.10 | 73.85 ± 2.40 | 74.25 ± 1.93 | 74.30 ± 2.16 |
| Reddit-B | IMDB-M | 49.10 ± 1.33 | **51.27 ± 1.98** | 43.80 ± 2.59 | 48.00 ± 2.93 | 44.10 ± 2.05 | 43.90 ± 1.27 |
| COLLAB | IMDB-M | **50.47 ± 1.42** | 50.23 ± 0.92 | 43.80 ± 2.59 | 48.00 ± 2.93 | 44.10 ± 2.05 | 43.90 ± 1.27 |
| D&D | PROTEINS | **69.33 ± 2.55** | 68.52 ± 1.59 | 63.18 ± 1.94 | 65.11 ± 2.21 | 65.25 ± 1.85 | 65.38 ± 1.84 |

</div>

Test accuracy (%, mean ± std over ten runs), as in Table 2 of the paper. In every setting the better GTRANS variant beats the strongest baseline by **2.5–4.0 points** (and all four baselines by 2.5–7.5 points), showing that accurate graphon transfer directly improves downstream classification.



## 🚀 Quick Start

### Installation

```bash
# Python 3.7 recommended
pip install torch==1.7.1
pip install scikit-image==0.18.3 opencv-python==4.5.3.56

# PyTorch Geometric (CPU/CUDA 11.0 wheels)
pip install torch_spline_conv-1.2.0-cp37-cp37m-linux_x86_64.whl
pip install torch_scatter-2.0.5-cp37-cp37m-linux_x86_64.whl
pip install torch_sparse-0.6.8-cp37-cp37m-linux_x86_64.whl
pip install torch_cluster-1.5.8-cp37-cp37m-linux_x86_64.whl
pip install torch-geometric==1.6.3
```

> **Datasets** are loaded automatically from `torch_geometric.datasets` and saved to `../dataset/loaded/`.



### Running Experiments

#### 1 · Baseline GIN (No Mixup, No Transfer)

```bash
sh run_vanilla.sh
```

#### 2 · G-Mixup Without Transfer

```bash
sh run_gmixup.sh
```

Or run manually with custom options:

```bash
python gmixup_no_transfer_baseline.py \
  --dataset IMDB-BINARY \
  --gmixup True \
  --method ICE \
  --epoch 200 \
  --log_screen True
```

#### 3 · G-Mixup + GTRANS (Our Method) ⭐

```bash
python gmixup_transfer.py \
  --dataset IMDB-BINARY \
  --gmixup True \
  --use_transfer True \
  --epoch 200 \
  --log_screen True \
  --data_path ../dataset/loaded/
```


## ⚙️ Key Hyperparameters

| Parameter | Description | Default (GW) | Default (EGW) |
|:---|:---|:---:|:---:|
| `--delta` | Debiasing threshold $\delta$ | `0.15` | `0.18` |
| `--epsilon` | Entropic regularization $\epsilon$ (EGW only) | — | `0.01` |
| `--method` | Graphon estimator for baseline | `NS` | `NS` |
| `--epoch` | Training epochs | `200` | `200` |
| `--dataset` | Target dataset name | `IMDB-BINARY` | `IMDB-BINARY` |

> 💡 **Tip:** $\delta = 0.15$ works well for GW across most graphon types. For EGW, $\delta = 0.18$ and $\epsilon = 0.01$ are consistently optimal. Both can be selected automatically via network cross-validation (`--use_cv True`).




## 📚 Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{wang2025gtrans,
  title     = {Transfer Learning on Edge Connecting Probability Estimation Under Graphon Model},
  author    = {Wang, Yuyao and Cheng, Yu-Hung and Mukherjee, Debarghya and Cheng, Huimin},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2025}
}
```



## 📬 Contact

Questions or issues? Contact:

- **Yuyao Wang** — `yuyaow@bu.edu`



<div align="center">
<sub>Built with ❤️ for better graph inference under data scarcity · NeurIPS 2025</sub>
</div>
