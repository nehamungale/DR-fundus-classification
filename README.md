# Multi-Channel Attention Fusion for Robust Diabetic Retinopathy Classification

This repository contains the full implementation of a novel **multi-channel fusion architecture** for Diabetic Retinopathy (DR) classification, inspired by cross-domain research in **driverless cars**, **medical imaging**, and **multimodal deep learning**. 
The project explores **robust feature merging, out-of-distribution resilience, explainability, and noise-handling**, with a focus on real-world deployment reliability.

---

## Project Goals

- Develop a **multi-channel DR classifier** combining:
  - standard fundus images  
  - enhanced contrast images  
  - vessel-segmented representations  
  - texture-focused channel (CLAHE / Laplacian / frequency-domain filters)

- Build a **Cross-Domain Fusion Attention Module (CDFAM)** inspired by:
  - multimodal fusion in autonomous driving  
  - spatial–temporal reliability modeling  
  - uncertainty-informed gating mechanisms  

- Ensure **robustness** to:
  - poor lighting  
  - blur  
  - noise  
  - image acquisition variability across devices  

- Provide **transparent explainability** using:
  - Grad-CAM++
  - Channel-wise relevance maps
  - Attention rollout visualizations

- Scaffold a **reproducible research pipeline** executable through both:
  - Jupyter Notebooks  
  - VS Code Python environment  

---

## Repository Structure


---

## Model Overview

### Multi-Channel Input Design
Each image is transformed into **three complementary channels**:

| Channel | Purpose |
|--------|---------|
| Raw fundus image | Global structural features |
| Vessel map | Vascular topology, tortuosity, microaneurysms |
| Texture-enhanced image | Exudates, haemorrhages, fine-grained lesions |

### Cross-Domain Fusion Attention Module (CDFAM)

Key innovations inspired by **driverless cars** research:
- **Reliability gating** similar to LiDAR–camera fusion  
- **Spatial attention pooling** for hazard regions  
- **Cross-channel coherence scoring** (reduces false positives)  
- **Noise-adaptive weighting** using quality assessment heuristics  

---

## Installation

```bash
git clone https://github.com/yourusername/dr-multichannel-fusion.git
cd dr-multichannel-fusion
pip install -r requirements.txt
```

## Dataset Notes

This project supports the dataset: APTOS 2019 (Kaggle DR Detection)

Instructions for downloading are provided inside data/README.md.

## Evaluation Metrics

- Quadratic Weighted Kappa (QWK)
- F1-score (macro)
- AUROC (per class)
- Calibration metrics (ECE/MCE)
- Robustness to noise & device shift

## Explainability

The project supports multiple interpretability tools:
- Grad-CAM++
- Attention Rollout
- Integrated Gradients
- Channel importance heatmaps
