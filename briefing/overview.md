# Overview

- **Paper ID:** 2504.04294
- **Title:** 3R-GS: Best Practice in Optimizing Camera Poses Along with 3DGS
- **Domain:** Computer Vision / Neural Rendering / 3D Reconstruction
- **TL;DR:** 3R-GS jointly optimizes 3D Gaussians and camera poses from imperfect MASt3R-SfM outputs by combining MCMC-based 3DGS (for initialization robustness), an MLP-based global pose refiner (for efficient pose optimization), and an epipolar distance loss (for geometric supervision), achieving superior novel view synthesis and camera pose accuracy.

## Short Summary

3D Gaussian Splatting (3DGS) has become a dominant approach for real-time neural rendering, but it requires accurate camera poses typically obtained from Structure-from-Motion (SfM). While recent learning-based methods like MASt3R provide more robust pose estimation than COLMAP, their poses still lack pixel-level accuracy needed for high-quality 3DGS reconstruction. 3R-GS addresses this by jointly optimizing 3D Gaussians and camera poses through three key innovations: (1) MCMC-based 3DGS training for robustness to imperfect initialization, (2) an MLP-based global pose refiner that models inter-camera correlations, and (3) a rendering-free epipolar distance loss providing direct geometric supervision. Evaluated on Tanks and Temples, Mip-NeRF360, and DTU datasets, 3R-GS significantly outperforms baseline 3DGS and competing methods in both novel view synthesis quality and camera pose accuracy.

## Key Results

- **Novel View Synthesis**: 3R-GS achieves PSNR improvements of 2-5 dB over baseline 3DGS with identical MASt3R-SfM camera poses (e.g., Truck: 24.82 vs 20.91 PSNR on Tanks and Temples)
- **Camera Pose Estimation**: 3R-GS reduces rotation error by 3-5x compared to 3DGS with camera optimization (e.g., Truck: 0.16° vs 0.83° rotation error)
- **Robustness**: 3R-GS succeeds on full-video scenes where CF-3DGS fails entirely (e.g., Meetingroom), demonstrating robustness to imperfect initialization
- **Efficiency**: Single-GPU training on RTX 4090 (24GB), comparable computational overhead to standard 3DGS
