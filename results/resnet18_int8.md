**ResNet18 (ONNX INT8)** on test: accuracy 1.000, macro F1 1.000

| Class | Precision | Recall | F1 | Images |
| --- | ---: | ---: | ---: | ---: |
| crazing | 1.000 | 1.000 | 1.000 | 30 |
| inclusion | 1.000 | 1.000 | 1.000 | 30 |
| patches | 1.000 | 1.000 | 1.000 | 30 |
| pitted_surface | 1.000 | 1.000 | 1.000 | 30 |
| rolled-in_scale | 1.000 | 1.000 | 1.000 | 30 |
| scratches | 1.000 | 1.000 | 1.000 | 30 |

Confusion matrix, rows true, columns predicted:

| | Cr | In | Pa | PS | RS | Sc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cr | 30 | 0 | 0 | 0 | 0 | 0 |
| In | 0 | 30 | 0 | 0 | 0 | 0 |
| Pa | 0 | 0 | 30 | 0 | 0 | 0 |
| PS | 0 | 0 | 0 | 30 | 0 | 0 |
| RS | 0 | 0 | 0 | 0 | 30 | 0 |
| Sc | 0 | 0 | 0 | 0 | 0 | 30 |
