Test accuracy on corrupted copies of the 180 test images. Level 0 is the clean image.

| Corruption | Level | Strength | HOG + linear SVM | ResNet18 | ResNet18 INT8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gaussian noise | 0 | sigma 0 | 0.644 | 1.000 | 1.000 |
| Gaussian noise | 1 | sigma 5 | 0.572 | 1.000 | 1.000 |
| Gaussian noise | 2 | sigma 10 | 0.433 | 1.000 | 1.000 |
| Gaussian noise | 3 | sigma 20 | 0.350 | 0.900 | 0.900 |
| Gaussian noise | 4 | sigma 30 | 0.217 | 0.694 | 0.717 |
| Gaussian blur | 0 | sigma (px) 0 | 0.644 | 1.000 | 1.000 |
| Gaussian blur | 1 | sigma (px) 0.5 | 0.622 | 1.000 | 1.000 |
| Gaussian blur | 2 | sigma (px) 1 | 0.517 | 0.994 | 0.994 |
| Gaussian blur | 3 | sigma (px) 2 | 0.278 | 0.956 | 0.961 |
| Gaussian blur | 4 | sigma (px) 3 | 0.183 | 0.706 | 0.733 |
| Brightness | 0 | offset 0 | 0.644 | 1.000 | 1.000 |
| Brightness | 1 | offset 25 | 0.661 | 0.989 | 0.989 |
| Brightness | 2 | offset 50 | 0.617 | 0.956 | 0.967 |
| Brightness | 3 | offset 75 | 0.544 | 0.800 | 0.822 |
| Brightness | 4 | offset 100 | 0.483 | 0.667 | 0.711 |
| Contrast | 0 | factor 1 | 0.644 | 1.000 | 1.000 |
| Contrast | 1 | factor 0.75 | 0.633 | 0.989 | 0.989 |
| Contrast | 2 | factor 0.5 | 0.617 | 0.800 | 0.800 |
| Contrast | 3 | factor 0.35 | 0.539 | 0.583 | 0.583 |
| Contrast | 4 | factor 0.2 | 0.400 | 0.356 | 0.367 |
| JPEG | 0 | quality 100 | 0.644 | 1.000 | 1.000 |
| JPEG | 1 | quality 50 | 0.550 | 1.000 | 1.000 |
| JPEG | 2 | quality 25 | 0.506 | 1.000 | 1.000 |
| JPEG | 3 | quality 10 | 0.239 | 0.922 | 0.922 |
| JPEG | 4 | quality 5 | 0.167 | 0.661 | 0.661 |
| Motion blur | 0 | length (px) 0 | 0.644 | 1.000 | 1.000 |
| Motion blur | 1 | length (px) 3 | 0.572 | 0.994 | 0.994 |
| Motion blur | 2 | length (px) 5 | 0.433 | 0.817 | 0.822 |
| Motion blur | 3 | length (px) 9 | 0.217 | 0.633 | 0.661 |
| Motion blur | 4 | length (px) 15 | 0.172 | 0.467 | 0.483 |
| Speckle noise | 0 | sigma 0 | 0.644 | 1.000 | 1.000 |
| Speckle noise | 1 | sigma 0.05 | 0.533 | 1.000 | 1.000 |
| Speckle noise | 2 | sigma 0.1 | 0.439 | 1.000 | 0.994 |
| Speckle noise | 3 | sigma 0.2 | 0.294 | 0.894 | 0.889 |
| Speckle noise | 4 | sigma 0.3 | 0.233 | 0.589 | 0.572 |
| Gamma | 0 | exponent 1 | 0.644 | 1.000 | 1.000 |
| Gamma | 1 | exponent 1.3 | 0.656 | 1.000 | 1.000 |
| Gamma | 2 | exponent 1.6 | 0.628 | 1.000 | 0.994 |
| Gamma | 3 | exponent 2 | 0.617 | 0.956 | 0.956 |
| Gamma | 4 | exponent 2.5 | 0.583 | 0.861 | 0.894 |
