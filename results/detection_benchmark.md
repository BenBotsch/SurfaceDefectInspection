| Runtime | Device | AP50 | AP50-95 | Model size | Median latency | p95 latency |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ONNX Runtime FP32 | Intel64 Family 6 Model 165 Stepping 5, GenuineIntel, 6 threads | 0.667 | 0.289 | 76.6 MB | 40.31 ms | 55.53 ms |
| PyTorch CUDA FP32 | Quadro RTX 4000 | 0.667 | 0.289 | 76.5 MB | 18.72 ms | 23.30 ms |
| TensorRT FP32 | Quadro RTX 4000 | 0.667 | 0.289 | 132.2 MB | 10.15 ms | 10.41 ms |
| TensorRT FP16 | Quadro RTX 4000 | 0.666 | 0.290 | 43.1 MB | 8.87 ms | 9.74 ms |

Batch 1, with one test image decoded beforehand. Preprocessing, inference, the copy to and from the GPU and non-maximum suppression are timed together over 200 calls after 20 warm-up calls. Average precision is from the full test split through the same runtime.
