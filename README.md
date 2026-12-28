# FloodSAM2: Adaptive SAR Contrast Calibration and Structured Subpixel Decoding for Bitemporal Flood Change Detection

Official PyTorch implementation of **FloodSAM2** (*Adaptive SAR Contrast Calibration and Structured Subpixel Decoding for Bitemporal Flood Change Detection*, Jiaqi Zhou, Quan Cui, and Gaodian Zhou*, School of Automation and Electronic Information, Xiangtan University).

<p align="center">
  <img src="assets/framework.png" width="96%" alt="FloodSAM2 Architecture">
</p>

## Highlights

- **Parameter-Efficient Frozen-SAM2 Framework**: Preserves generalizable structural priors from a fully frozen SAM2 Hiera-L encoder while optimizing lightweight task-specific modules (**3.86M** trainable parameters across both benchmarks).
- **Adaptive Radiometric Contrast Interaction (`ARCI`)**: Embedded at Stage 2 of the encoder to estimate tile-level flood/background intensity-difference moments, remove uniform background shifts via midpoint centering, align dominant contrasts through a reliability gate, and symmetrically inject positive/negative evidence into both temporal streams.
- **SAR-Guided Structured Subpixel Decoder (`SGSD`)**: Operates at half resolution with lossless $2\times$ `PixelUnshuffle` SAR cue fusion, predicting 16 joint $2\times 2$ binary label configurations and recovering sharp full-resolution flood masks via exact probabilistic marginalization.

## Main Results

| Dataset | Method | OA (%) | F1 (%) | Flood IoU (%) | mIoU (%) | BF1 (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **S1GFloods** | Frozen SAM2 | 97.99 | 96.81 | 93.81 | 95.46 | 93.84 |
| **S1GFloods** | **FloodSAM2 (Ours)** | **98.44** | **97.52** | **95.17** | **96.45** | **95.59** |
| **OmbriaS1** | Frozen SAM2 | 85.29 | 78.80 | 65.01 | 72.39 | 51.12 |
| **OmbriaS1** | **FloodSAM2 (Ours)** | **88.53** | **84.17** | **72.66** | **78.08** | **58.63** |

Compared with the frozen SAM2 baseline, FloodSAM2 reduces trainable parameters by **33.5%**, peak training memory by **41.2%–48.8%**, and FP32 single-tile inference latency by **19.5%** on an RTX 3090 GPU.

## Repository Structure

```text
FloodSAM2/
├── assets/
│   └── framework.png        # Overall architecture of FloodSAM2
├── floodsam2/
│   ├── __init__.py
│   ├── arci.py              # Adaptive Radiometric Contrast Interaction (ARCI)
│   ├── sgsd.py              # SAR-Guided Structured Subpixel Decoder (SGSD)
│   └── losses.py            # Joint pixelwise, occupancy, and 2x2 pattern losses
├── requirements.txt
└── LICENSE
```

## Quick Start

```bash
pip install -r requirements.txt
```

```python
import torch
from floodsam2 import ARCI, SGSD, FloodSAM2Loss

# Stage-2 bitemporal features (B, 288, 32, 32) and normalized SAR tiles (B, 1, 256, 256)
f2_pre = torch.randn(2, 288, 32, 32)
f2_post = torch.randn(2, 288, 32, 32)
sar_pre = torch.randn(2, 1, 256, 256).clamp(-1, 1)
sar_post = torch.randn(2, 1, 256, 256).clamp(-1, 1)

arci = ARCI(in_channels=288, proj_dim=32, tau=8.0, clip_bound=4.0)
f2_pre_out, f2_post_out, occ_logits = arci(f2_pre, f2_post, sar_pre, sar_post)

# Half-resolution aggregated decoder feature (B, 256, 128, 128)
f128 = torch.randn(2, 256, 128, 128)
sgsd = SGSD(in_channels=256, mid_channels=32)
log_probs, pattern_logits = sgsd(f128, sar_pre, sar_post)

# Joint training objective
targets = torch.randint(0, 2, (2, 256, 256))
criterion = FloodSAM2Loss(lambda_dice=0.3, lambda_occ=0.1, lambda_pat=0.1, lambda_mix=0.015)
loss, stats = criterion(log_probs, occ_logits, pattern_logits, targets)
```

> **Note**: Full dataset preparation scripts and pretrained weights will be added upon paper acceptance.

## Datasets

- **S1GFloods**: [DAM-Net (ISPRS 2024)](https://doi.org/10.1016/j.isprsjprs.2024.05.018)
- **OmbriaS1**: [OmbriaNet (IEEE JSTARS 2022)](https://doi.org/10.1109/JSTARS.2022.3155559)

## Citation

If you find this repository helpful for your research, please consider citing our work:

```bibtex
@article{zhou2026floodsam2,
  author  = {Jiaqi Zhou and Quan Cui and Gaodian Zhou},
  title   = {FloodSAM2: Adaptive SAR Contrast Calibration and Structured Subpixel Decoding for Bitemporal Flood Change Detection},
  journal = {IEEE Geoscience and Remote Sensing Letters},
  year    = {2026}
}
```
