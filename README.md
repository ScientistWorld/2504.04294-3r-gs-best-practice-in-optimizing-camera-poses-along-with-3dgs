# 3R-GS: Best Practice in Optimizing Camera Poses Along with 3DGS

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2504.04294"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2504.04294-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2504.04294](https://arxiv.org/abs/2504.04294) |
|:---|:---|
| **Domain** | Computer Vision / Neural Rendering / 3D Reconstruction |
| **TL;DR** | 3R-GS jointly optimizes 3D Gaussians and camera poses from imperfect MASt3R-SfM outputs by combining MCMC-based 3DGS (for initialization robustness), an MLP-based global pose refiner (for efficient pose optimization), and an epipolar distance loss (for geometric supervision), achieving superior novel view synthesis and camera pose accuracy. |

## Summary

3D Gaussian Splatting (3DGS) has become a dominant approach for real-time neural rendering, but it requires accurate camera poses typically obtained from Structure-from-Motion (SfM). While recent learning-based methods like MASt3R provide more robust pose estimation than COLMAP, their poses still lack pixel-level accuracy needed for high-quality 3DGS reconstruction. 3R-GS addresses this by jointly optimizing 3D Gaussians and camera poses through three key innovations: (1) MCMC-based 3DGS training for robustness to imperfect initialization, (2) an MLP-based global pose refiner that models inter-camera correlations, and (3) a rendering-free epipolar distance loss providing direct geometric supervision. Evaluated on Tanks and Temples, Mip-NeRF360, and DTU datasets, 3R-GS significantly outperforms baseline 3DGS and competing methods in both novel view synthesis quality and camera pose accuracy.

## Problem

Given a set of images captured without known camera poses in challenging scenes (e.g., textureless regions, pure rotational motions, sparse views), how can we simultaneously reconstruct high-quality 3D representations and accurate camera poses?

## The paper's method

3R-GS is a robust framework for jointly optimizing 3D Gaussian Splatting (3DGS) parameters and camera poses from imperfect camera estimates produced by MASt3R-SfM. The method addresses two key challenges: (1) sensitivity to imperfect initialization due to 3DGS's limited adaptability, and (2) inefficient camera pose optimization caused by 3DGS's per-camera rendering mechanism.

## Key results of the paper

- **Novel View Synthesis**: 3R-GS achieves PSNR improvements of 2-5 dB over baseline 3DGS with identical MASt3R-SfM camera poses (e.g., Truck: 24.82 vs 20.91 PSNR on Tanks and Temples)
- **Camera Pose Estimation**: 3R-GS reduces rotation error by 3-5x compared to 3DGS with camera optimization (e.g., Truck: 0.16° vs 0.83° rotation error)
- **Robustness**: 3R-GS succeeds on full-video scenes where CF-3DGS fails entirely (e.g., Meetingroom), demonstrating robustness to imperfect initialization
- **Efficiency**: Single-GPU training on RTX 4090 (24GB), comparable computational overhead to standard 3DGS

## Run it

```bash
pip install sciworld
sw research 2504.04294 --mode innovate --agent claude-code
sw evaluate 2504.04294
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

