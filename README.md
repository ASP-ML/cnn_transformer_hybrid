<div align="center">

# CNN-Transformer for Motor Imagery EEG Classification

[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg?style=for-the-badge&logo=pytorch)](https://pytorch.org/)
[![Paper](https://img.shields.io/badge/DOI-10.1016%2Fj.bspc.2026.111641-0077c2.svg?style=for-the-badge)](https://doi.org/10.1016/j.bspc.2026.111641)
[![License](https://img.shields.io/badge/License-MIT-blue.svg?style=for-the-badge)](LICENSE)

**A lightweight, modular, and calibration-free hybrid neural network for decoding subject-independent Motor Imagery from low-density EEG.**

</div>

## 📌 Overview

This repository contains the official PyTorch implementation of the **CNN-Transformer hybrid architecture** designed for the robust decoding of Motor Imagery (MI) signals. Unlike traditional deep learning approaches that rely on dense 64+ channel caps, this model is optimized for a **reduced 8-channel sensorimotor montage**—making it highly suitable for clinical and edge-computing BCI applications.

### Key Architectural Highlights
- **Convolutional Front-End**: Utilizes temporal and depthwise-separable convolutions to extract robust spatiotemporal features while keeping the parameter count low.
- **Transformer Encoder**: Applies a self-attention mechanism over the extracted feature sequence to capture long-range temporal dynamics, effectively identifying *when* critical ERD/ERS physiological events occur.
- **Computational Efficiency**: The optimal architecture (`nb2_h6`) requires only **0.232 M parameters** and **0.034 GFLOPs**, achieving an offline CPU inference latency of **~2.72 ms** per trial.

---

## 📂 Repository Structure

The entire operational codebase has been modularized and is located inside the `models/07_modular_hybrid/` directory.

```text
models/07_modular_hybrid/
├── data/                       # PyTorch Dataset and DataLoader for PhysioNet EEGMMI
├── models/                     # Neural network definitions (CNN-Transformer, baseline CNNs)
├── training/                   # Training loops, evaluation, and 5-fold CV routines
├── utils/                      # Configuration, logging, random seed control, and helpers
├── visualization/              # Interpretability maps (attention, saliency, t-SNE)
├── config.py                   # Centralized configuration file for hyperparameters
├── main.py                     # Entry point for standard training and evaluation
├── run_baselines.py            # Execution script for training CNN-only and EEGNet baselines
├── run_ablations.py            # Script for replicating architectural and data augmentation ablations
├── run_reviewer_analysis.py    # Generates interpretability figures (Saliency/Attention)
└── scripts/                    # Auxiliary scripts
    └── benchmark_cpu.py        # Script for calculating single-threaded CPU inference latency
```

> **Note on Legacy Code**: Older exploratory pipelines (e.g., `04_hybrid`) and private reviewer files have been removed from tracking to maintain repository clarity.

---

## 🚀 Getting Started

### Prerequisites
Ensure you have Python 3.9+ installed. The required dependencies include:
- `torch`, `torchaudio`, `torchvision`
- `numpy`, `pandas`, `scipy`
- `mne` (for loading raw EEG `.edf` files)
- `matplotlib`, `seaborn` (for visualization)

### Installation & Setup

1. **Clone the repository:**
```bash
git clone https://github.com/ASP-ML/cnn_transformer_hybrid.git
cd cnn_transformer_hybrid
```

2. **Set up the virtual environment and install dependencies:**
```bash
python -m venv .venv

# On Linux/macOS:
source .venv/bin/activate
# On Windows:
# .venv\Scripts\activate

pip install -r requirements.txt
```

3. **Navigate to the active codebase module:**
```bash
cd models/07_modular_hybrid
```

---

## 💻 Usage & Execution

### 1. Train the Main CNN-Transformer Model
To execute the subject-wise 5-fold cross-validation protocol using the optimal proposed architecture (`nb2_h6`):
```bash
python main.py
```
*Outputs*: Model checkpoints, loss/accuracy curves, confusion matrices, and detailed fold metrics are saved in the configured output directory (e.g., `ModeloW/nb2_h6/`).

### 2. Train State-of-the-Art Baselines
To evaluate the controlled baselines (CNN-only and EEGNet) under the exact same data preparation and cross-validation protocol:
```bash
python run_baselines.py
```

### 3. Run Ablation Studies
To systematically evaluate the contribution of individual architectural components (e.g., Transformer vs CNN depth) or data augmentation techniques (e.g., Spatial Masking, Gaussian Noise):
```bash
python run_ablations.py
```

### 4. Interpretability & Computational Benchmarking
To visualize the learned features through class-conditional **Self-Attention Maps**, **Saliency Maps**, and **t-SNE projections**:
```bash
python run_reviewer_analysis.py
```

To explicitly measure the offline forward-pass latency of the model on a standard CPU:
```bash
python scripts/benchmark_cpu.py
```



---

## 📊 Main Results (PhysioNet L/R Classification)

| Method | F1-Score (Macro) | Accuracy |
| :--- | :---: | :---: |
| **Proposed CNN-Transformer** | **81.6% ± 2.5%** | **81.6% ± 2.5%** |
| CNN-only Baseline | 75.3% ± 1.6% | 75.3% ± 1.6% |
| EEGNet (Reproduced) | 81.5% ± 3.4% | 81.6% ± 3.4% |

*(Evaluated under strict subject-independent 5-fold cross-validation)*

---

## 📝 Citation
 
If you use this code, models, or methodology in your research, please consider citing our work:
 
```bibtex
@article{CUASCOTA2027111641,
  title = {Classification of motor imagery EEG signals using CNN–Transformer hybrid models},
  journal = {Biomedical Signal Processing and Control},
  volume = {131},
  pages = {111641},
  year = {2027},
  issn = {1746-8094},
  doi = {https://doi.org/10.1016/j.bspc.2026.111641},
  url = {https://www.sciencedirect.com/science/article/pii/S1746809426021993},
  author = {Joel Cuascota and Noel Pérez-Pérez and Jorge Oliveira and Maria Baldeon-Calisto and Nathaly Orozco Garzón and Henry Carvajal Mora and José Vega-Sánchez and Edgar A. Marquez},
  keywords = {Brain–computer interfaces, Electroencephalography, Motor imagery, Cross-subject decoding, Convolutional neural networks},
  abstract = {Motor imagery-based brain–computer interfaces aim to translate electroencephalographic activity into control commands without requiring overt movement. However, strong inter-subject variability, exacerbated by the limited spatial resolution of compact electrode montages, makes subject-independent decoding particularly challenging. This work presents a compact hybrid convolutional neural network–Transformer architecture designed for stable binary left/right motor imagery decoding using a low-density eight-channel sensorimotor montage. The model integrates convolutional feature extraction with a parameter-efficient temporal self-attention mechanism to capture both localized spatiotemporal patterns and long-range temporal dependencies in the electroencephalographic signal. Under strict subject-wise five-fold cross-validation on the PhysioNet EEG Motor Movement/Imagery dataset, the proposed convolutional neural network–Transformer achieved a mean macro F1-score of 0.816. Moreover, the statistical analysis revealed no significant performance difference (p>0.05) relative to larger architectural variants, thus justifying the selection of the proposed compact model for its computational efficiency and scalability. With only 0.232 million parameters and approximately 0.034 giga-floating-point operations per forward pass, the proposed convolutional neural network–Transformer constitutes a compact and resource-efficient backbone that supports low-latency subject-independent motor imagery decoding under low-density EEG.}
}
```

**APA format:**

> Cuascota, J., Pérez-Pérez, N., Oliveira, J., Baldeon-Calisto, M., Orozco Garzón, N., Carvajal Mora, H., Vega-Sánchez, J., & Marquez, E. A. (2027). Classification of motor imagery EEG signals using CNN–Transformer hybrid models. *Biomedical Signal Processing and Control*, *131*, 111641. https://doi.org/10.1016/j.bspc.2026.111641

---

## 📜 License

This project is released under the [MIT License](LICENSE).

Copyright (c) 2026 Cuascota et al.
