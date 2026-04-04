# Evaluation

## Metrics

### Novel View Synthesis (NVS) Metrics
- **PSNR** (Peak Signal-to-Noise Ratio): Measures pixel-level accuracy of rendered images vs ground truth. Higher is better.
- **SSIM** (Structural Similarity Index): Measures perceptual similarity of rendered images vs ground truth. Higher is better (0 to 1).
- **LPIPS** (Learned Perceptual Image Patch Similarity): Measures perceptual similarity using deep features. Lower is better (0 to 1).

### Camera Pose Estimation Metrics
- **Rotation Error** (degrees): Average rotation angle error between estimated and ground truth camera orientations. Lower is better.
- **ATE (Absolute Trajectory Error)** in meters: RMSE of the aligned camera position trajectory vs ground truth. Lower is better.

Camera poses are aligned to ground truth using Procrustes analysis on camera locations (to account for similarity transformations), following standard protocol.

## Baselines and Targets

### Standard Baselines
- **3DGS with MASt3R-SfM poses**: Vanilla 3D Gaussian Splatting trained with MASt3R-SfM camera poses (the paper's baseline)
- **Spann3R**: End-to-end 3D reconstruction method
- **ZeroGS**: 3DGS from unposed images
- **CF-3DGS**: COLMAP-free 3DGS with progressive training

### Target Performance (from the paper on Tanks and Temples, Mip-NeRF360, and DTU datasets)
The paper's proposed method achieves the following representative ranges:
- NVS: PSNR 24-35, SSIM 0.77-0.94, LPIPS 0.07-0.25 (per-scene)
- Pose: Rotation error 0.03°-0.32°, ATE 0.002-0.023m (per-scene)

### Evaluation Conditions
- 3DGS baseline uses the same MASt3R-SfM camera poses as input
- Camera pose optimization is enabled for the 3DGS baseline (gsplat's built-in feature)
- The proposed method additionally uses MLP-based pose refinement and epipolar geometric constraints
- All methods trained on the same training views; evaluation on held-out test views

## Evaluation Protocol

1. **Dataset**: Use the official splits from Tanks and Temples, Mip-NeRF360, and DTU datasets. For each scene, designate training views and test views per the standard evaluation protocol.
2. **Input**: Images + initial camera poses from MASt3R-SfM (or COLMAP for comparison experiments). For NVS evaluation, test-time rendering optimization obtains optimal test poses.
3. **Training**: Run each method (baseline and proposed) on each scene with the same training configuration. For fair comparison, use identical hyperparameters across methods where applicable.
4. **NVS Evaluation**: Render all test view images using each method's trained model. Compute PSNR, SSIM, and LPIPS between rendered and ground truth test images.
5. **Pose Evaluation**: For camera pose accuracy on training views, align estimated poses with ground truth using Procrustes, then compute rotation error and ATE.
6. **Aggregation**: Report per-scene metrics and mean metrics across scenes within each dataset. Higher weight on the primary metrics (PSNR for NVS, rotation/ATE for pose).
