# Experiment Overview

## mipnerf360_bicycle_core
Starting from an imperfect, automatically estimated camera initialisation of a
real outdoor scene (Mip-NeRF360 bicycle, 169 training images), can a method
recover both a scene model that renders unseen views faithfully and training
camera poses that agree with a high-quality reference reconstruction?

- **Benefit side** — novel-view synthesis on held-out views that are never
  trained on: PSNR, SSIM, LPIPS.
- **Constraint side** — registration accuracy of the method's own final
  training-camera poses: mean and worst rotation error and trajectory error
  after similarity alignment. Rendering gains obtained by letting the cameras
  drift away from the true geometry show up here.

The paper's comparison is against the standard pipeline that optimises the
scene and each camera's pose directly from the same initialisation. The hidden
test uses held-out views and training cameras that the visible train slice
does not score.
