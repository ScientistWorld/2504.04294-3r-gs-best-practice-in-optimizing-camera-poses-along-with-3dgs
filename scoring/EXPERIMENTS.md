# Experiment Overview

## mipnerf360_bicycle_core
Tests the benchmark’s core question on a concrete real scene: starting from
imperfect poses, a method should improve held-out PSNR/SSIM and recovered
camera geometry relative to a matched baseline run on the same data. LPIPS is
also reported to expose perceptual regressions that PSNR/SSIM may miss.
