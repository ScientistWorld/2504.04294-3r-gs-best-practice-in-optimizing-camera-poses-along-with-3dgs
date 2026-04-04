# Paper's Method

## Key Contribution

3R-GS is a robust framework for jointly optimizing 3D Gaussian Splatting (3DGS) parameters and camera poses from imperfect camera estimates produced by MASt3R-SfM. The method addresses two key challenges: (1) sensitivity to imperfect initialization due to 3DGS's limited adaptability, and (2) inefficient camera pose optimization caused by 3DGS's per-camera rendering mechanism.

## Approach

### 1. MCMC-based 3DGS Optimization (3DGS-MCMC)
The method adopts 3DGS-MCMC, which reformulates 3D Gaussian training as Markov Chain Monte Carlo (MCMC) sampling. Instead of using heuristic densification/pruning strategies, Gaussians are treated as MCMC samples from a distribution that faithfully reconstructs the scene. The training follows Stochastic Gradient Langevin Dynamics (SGLD) updates with exploration noise, allowing Gaussians to escape local minima caused by imperfect initialization. This provides robustness to poor camera pose initialization.

### 2. MLP-Based Global Pose Refiner
To address the inefficiency of per-camera pose optimization, the method introduces a globally shared MLP that learns to predict pose corrections from learnable per-camera embeddings. For each camera i, the MLP predicts corrections ΔT_i = R_MLP(z_i) where z_i is a learnable embedding. This captures global pose correlations (e.g., shared drift errors) that individual camera optimization cannot handle.

### 3. Rendering-Free Epipolar Distance Loss
A geometric constraint based on symmetric epipolar distance is used to directly supervise camera poses using pairwise image correspondences from MASt3R-SfM. Given correspondence matches M^(n,m) between image pairs and the fundamental matrix F derived from camera poses, the loss is:
L_geo = (1/|E|) * Σ_{(n,m)∈E} (1/|M^(n,m)|) * Σ_{(x,x')∈M^(n,m)} conf_i * d(x, x')
where d is the symmetric epipolar distance. Unlike 3D-2D or 3D-3D losses that require depth, epipolar loss only needs correspondences and camera poses, making it "rendering-free" and efficient. All image pairs in the scene graph are used at each step for global optimization.

### 4. Training Objective
The complete training objective is:
L_total = L_orig + λ_geo * L_geo + L_reg
where L_orig is the standard 3DGS loss (L1 + D-SSIM), L_geo is the epipolar loss (weighted by λ_geo = 2, decaying to 0 after 3000 iterations), and L_reg is the 3DGS-MCMC regularization promoting parsimonious Gaussian usage.

## Main Claims

1. **Primary claim**: Joint optimization of 3D Gaussians and camera poses using MCMC + MLP refiner + epipolar loss significantly outperforms baseline 3DGS with MASt3R-SfM poses for both NVS and camera pose estimation
2. **Secondary claim**: The MLP-based pose refiner captures global pose correlations better than per-camera optimization
3. **Secondary claim**: The epipolar loss provides efficient geometric supervision without requiring rendering or depth computation
4. **Secondary claim**: The method is robust to imperfect initialization (from MASt3R-SfM), whereas vanilla joint optimization fails
