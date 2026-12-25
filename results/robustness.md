Test accuracy on corrupted copies of the 180 test images. Level 0 is the clean image.

| Corruption | Level | Strength | HOG + linear SVM | ResNet18 | ResNet18 INT8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gaussian noise | 0 | sigma 0 | 0.611 | 1.000 | 1.000 |
| Gaussian noise | 1 | sigma 5 | 0.533 | 1.000 | 1.000 |
| Gaussian noise | 2 | sigma 10 | 0.333 | 0.967 | 0.972 |
| Gaussian noise | 3 | sigma 20 | 0.300 | 0.822 | 0.844 |
| Gaussian noise | 4 | sigma 30 | 0.239 | 0.672 | 0.672 |
| Gaussian blur | 0 | sigma (px) 0 | 0.611 | 1.000 | 1.000 |
| Gaussian blur | 1 | sigma (px) 0.5 | 0.606 | 1.000 | 1.000 |
| Gaussian blur | 2 | sigma (px) 1 | 0.478 | 0.994 | 0.994 |
| Gaussian blur | 3 | sigma (px) 2 | 0.250 | 0.939 | 0.928 |
| Gaussian blur | 4 | sigma (px) 3 | 0.183 | 0.650 | 0.661 |
| Brightness | 0 | offset 0 | 0.611 | 1.000 | 1.000 |
| Brightness | 1 | offset 25 | 0.594 | 1.000 | 1.000 |
| Brightness | 2 | offset 50 | 0.567 | 0.983 | 0.972 |
| Brightness | 3 | offset 75 | 0.517 | 0.861 | 0.856 |
| Brightness | 4 | offset 100 | 0.461 | 0.794 | 0.794 |
| Contrast | 0 | factor 1 | 0.611 | 1.000 | 1.000 |
| Contrast | 1 | factor 0.75 | 0.606 | 0.994 | 0.994 |
| Contrast | 2 | factor 0.5 | 0.606 | 0.906 | 0.878 |
| Contrast | 3 | factor 0.35 | 0.567 | 0.644 | 0.628 |
| Contrast | 4 | factor 0.2 | 0.383 | 0.383 | 0.350 |
| JPEG | 0 | quality 100 | 0.611 | 1.000 | 1.000 |
| JPEG | 1 | quality 50 | 0.517 | 1.000 | 0.994 |
| JPEG | 2 | quality 25 | 0.478 | 0.994 | 0.989 |
| JPEG | 3 | quality 10 | 0.217 | 0.800 | 0.800 |
| JPEG | 4 | quality 5 | 0.172 | 0.550 | 0.533 |
| Motion blur | 0 | length (px) 0 | 0.611 | 1.000 | 1.000 |
| Motion blur | 1 | length (px) 3 | 0.544 | 1.000 | 0.994 |
| Motion blur | 2 | length (px) 5 | 0.422 | 0.811 | 0.806 |
| Motion blur | 3 | length (px) 9 | 0.256 | 0.706 | 0.700 |
| Motion blur | 4 | length (px) 15 | 0.239 | 0.539 | 0.556 |
| Speckle noise | 0 | sigma 0 | 0.611 | 1.000 | 1.000 |
| Speckle noise | 1 | sigma 0.05 | 0.483 | 1.000 | 1.000 |
| Speckle noise | 2 | sigma 0.1 | 0.378 | 0.972 | 0.972 |
| Speckle noise | 3 | sigma 0.2 | 0.272 | 0.878 | 0.894 |
| Speckle noise | 4 | sigma 0.3 | 0.250 | 0.683 | 0.683 |
| Gamma | 0 | exponent 1 | 0.611 | 1.000 | 1.000 |
| Gamma | 1 | exponent 1.3 | 0.617 | 1.000 | 1.000 |
| Gamma | 2 | exponent 1.6 | 0.611 | 0.917 | 0.900 |
| Gamma | 3 | exponent 2 | 0.589 | 0.850 | 0.839 |
| Gamma | 4 | exponent 2.5 | 0.578 | 0.683 | 0.650 |
