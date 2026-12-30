**FCOS with ResNet18** on the test split, 180 images with 404 boxes, seeds 0, 1, 2

| Class | Boxes | AP50 | AP50-95 |
| --- | ---: | ---: | ---: |
| crazing | 70 | 0.296 ± 0.023 | 0.086 ± 0.008 |
| inclusion | 71 | 0.754 ± 0.019 | 0.386 ± 0.031 |
| patches | 104 | 0.906 ± 0.004 | 0.515 ± 0.008 |
| pitted_surface | 47 | 0.685 ± 0.034 | 0.314 ± 0.020 |
| rolled-in_scale | 60 | 0.541 ± 0.015 | 0.182 ± 0.016 |
| scratches | 52 | 0.877 ± 0.055 | 0.309 ± 0.045 |
| **all** | 404 | **0.676 ± 0.014** | **0.299 ± 0.012** |

AP50 counts a detection as correct from an IoU of 0.5, AP50-95 is the COCO mean over the thresholds from 0.5 to 0.95. Values are the mean and the standard deviation over the seeds. Each run keeps the epoch with the best validation AP50-95.
