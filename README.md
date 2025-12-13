````markdown
# Transfer Learning on Edge Connecting Probability Estimation Under Graphon Model (NeurIPS'25)

![GTRANS Workflow](assets/gtrans_workflow.png)

## Overview

**GTRANS** is a transfer learning framework for estimating **edge connection probabilities** under the **graphon model**, tailored for **small-sample graphs**. The key idea is to leverage a **large source graph** via **Gromov-Wasserstein Optimal Transport**, together with an **adaptive debiasing mechanism** to mitigate negative transfer.

Graphon models provide a nonparametric foundation for modeling random graphs, but estimation quality can degrade substantially when the target graph is small. GTRANS transfers structural information from a larger graph to improve estimation in the small target graph, and achieves strong performance in both **simulation** and **real-world tasks** such as **link prediction** and **graph classification**.

---
## Requirements

We recommend **Python 3.7**.

### Core dependencies

```bash
pip install torch==1.7.1
pip install cudatoolkit==11.0
pip install opencv-python==4.5.3.56
pip install scikit-image==0.18.3
````

### PyTorch Geometric (PyG)

Install PyG and dependencies (matching PyTorch 1.7.1 / Python 3.7 wheels):

```bash
pip install torch_spline_conv-1.2.0-cp37-cp37m-linux_x86_64.whl
pip install torch_scatter-2.0.5-cp37-cp37m-linux_x86_64.whl
pip install torch_sparse-0.6.8-cp37-cp37m-linux_x86_64.whl
pip install torch_cluster-1.5.8-cp37-cp37m-linux_x86_64.whl
pip install torch-geometric==1.6.3
```

> **Note**: If you are on a different CUDA / OS setup, you may need to download the correct wheels for `torch_scatter`, `torch_sparse`, etc.

---

## Dataset

All datasets used in this project are from `torch_geometric.datasets` and will be downloaded automatically to:

```text
../dataset/loaded/
```

---

## Running Experiments

###  Baseline GIN (No Mixup, No Transfer)

```bash
sh run_vanilla.sh
```

---

### G-Mixup (No Transfer)

```bash
sh run_gmixup.sh
```

Or run manually:

```bash
python gmixup_no_transfer_baseline.py \
  --dataset IMDB-BINARY \
  --gmixup True \
  --method ICE \
  --epoch 200 \
  --log_screen True
```

---

### G-Mixup + GTRANS (Our Method)

```bash
python gmixup_transfer.py \
  --dataset IMDB-BINARY \
  --gmixup True \
  --use_transfer True \
  --epoch 200 \
  --log_screen True \
  --data_path ../dataset/loaded/
```



