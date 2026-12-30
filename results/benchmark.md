| Runtime | Device | Test accuracy | Model size | Median latency | p95 latency |
| --- | --- | ---: | ---: | ---: | ---: |
| PyTorch CPU | Intel64 Family 6 Model 165 Stepping 5, GenuineIntel, 6 threads | 1.000 | 44.8 MB | 19.44 ms | 22.31 ms |
| PyTorch CUDA | Quadro RTX 4000 | 1.000 | 44.8 MB | 3.42 ms | 4.56 ms |
| ONNX Runtime FP32 | Intel64 Family 6 Model 165 Stepping 5, GenuineIntel, 6 threads | 1.000 | 44.7 MB | 6.07 ms | 8.13 ms |
| ONNX Runtime INT8 | Intel64 Family 6 Model 165 Stepping 5, GenuineIntel, 6 threads | 1.000 | 11.3 MB | 4.62 ms | 5.63 ms |
| OpenCV DNN (C++) | same CPU, Docker on WSL2, 12 threads | n/a | 44.7 MB | 12.23 ms | 14.64 ms |

Batch 1, with one test image decoded beforehand. Preprocessing and inference are timed together over 200 calls after 20 warm-up calls. The C++ classifier reads the FP32 model and matches ONNX Runtime in the parity test, so its accuracy was not measured separately.
