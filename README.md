# PURE: Purging Unrelated Representations for Content-Agnostic Forgery Detection

Official implementation of **"PURE: Purging Unrelated Representations for Content-Agnostic Forgery Detection"**

## Overview

PURE addresses the spurious correlation problem in AI-generated image detection through:
- **CSG mechanism**: Disentangles semantic from nuisance factors
- **GMM prototype alignment**: Suppresses category-specific content priors

## Results

| Method | CIFAKE | GenImage | DFD | DFDC | Avg. |
|--------|--------|----------|-----|------|------|
| FatFormer | 91.0 | 97.8 | 90.1 | 85.0 | 90.98 |
| **PURE** | **93.6** | **99.8** | **94.0** | **90.7** | **94.53** |

## Data Preparation

Organize datasets:
```
data/
├── cifake/
│   ├── train/
│   │   ├── real/
│   │   └── fake/
│   ├── val/
│   └── test/
```
## Training

**Quick start:**
```bash
qsub run.sh
```
**Key arguments:**
- `MODE={train|test|all}`: Run mode - `train` for training only, `test` for evaluation only, `all` for both (use with run.sh)
- `--use_gmm`: Enable GMM alignment
- `--gmm_K`: Number of prototypes (default: 5)
- `--freeze_clip`: Freeze CLIP encoder
- `--w_cls`, `--w_recon`, `--w_kl`, `--w_clip`: Loss weights

## Related Links

For our checkpoints and data, we will release it once paper get accepted.


