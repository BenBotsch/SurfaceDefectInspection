**HOG + linear SVM** on test: accuracy 0.611, macro F1 0.599

95 % Wilson interval of the accuracy: 0.538 to 0.679, from 180 images.

| Class | Precision | Recall | F1 | Images |
| --- | ---: | ---: | ---: | ---: |
| crazing | 0.545 | 0.600 | 0.571 | 30 |
| inclusion | 0.550 | 0.733 | 0.629 | 30 |
| patches | 0.526 | 0.333 | 0.408 | 30 |
| pitted_surface | 0.609 | 0.467 | 0.528 | 30 |
| rolled-in_scale | 0.737 | 0.933 | 0.824 | 30 |
| scratches | 0.667 | 0.600 | 0.632 | 30 |

Confusion matrix, rows true, columns predicted:

| | Cr | In | Pa | PS | RS | Sc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cr | 18 | 0 | 5 | 4 | 3 | 0 |
| In | 0 | 22 | 0 | 3 | 0 | 5 |
| Pa | 8 | 4 | 10 | 1 | 4 | 3 |
| PS | 5 | 6 | 4 | 14 | 0 | 1 |
| RS | 2 | 0 | 0 | 0 | 28 | 0 |
| Sc | 0 | 8 | 0 | 1 | 3 | 18 |
