<div align="center">

# Surface Defect Inspection

**Steel surface defects, classified the same way in PyTorch, ONNX Runtime and C++.**

[![CI](https://github.com/BenBotsch/SurfaceDefectInspection/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/BenBotsch/SurfaceDefectInspection/actions/workflows/ci.yml)
[![Model](https://img.shields.io/github/v/tag/BenBotsch/SurfaceDefectInspection?label=model)](https://github.com/BenBotsch/SurfaceDefectInspection/releases)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776ab?logo=python&logoColor=white)
![PyTorch 2](https://img.shields.io/badge/PyTorch-2-ee4c2c?logo=pytorch&logoColor=white)
![ONNX opset 13](https://img.shields.io/badge/ONNX-opset%2013-005ced?logo=onnx&logoColor=white)
![C++ 17](https://img.shields.io/badge/C%2B%2B-17-00599c?logo=cplusplus&logoColor=white)
![OpenCV DNN](https://img.shields.io/badge/OpenCV-DNN-5c3ee8?logo=opencv&logoColor=white)
![TensorRT FP16](https://img.shields.io/badge/TensorRT-FP16-76b900?logo=nvidia&logoColor=white)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

[Live demo](https://benbotsch.github.io/SurfaceDefectInspection/) · [Case study](https://portfolio.bennybotsch.workers.dev/en/projects/surface-defect-inspection/) · [Model card](MODEL_CARD.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/readme/banner-dark.svg">
  <img src="docs/readme/banner.svg" alt="Five steps: split without overlapping images, train ResNet18 and an FCOS detector, export to ONNX, INT8 and TensorRT, run in Python, C++ and the browser, verify parity and robustness.">
</picture>

</div>

Classifies hot-rolled steel surface defects on the NEU surface defect database (NEU-DET) into six
classes, from a classical HOG + linear SVM baseline to a fine-tuned ResNet18. The model is exported
to ONNX and runs in three places that must agree: PyTorch, ONNX Runtime and a small C++ classifier
built on OpenCV DNN, which has its own preprocessing and a parity test against Python. An INT8 copy
of the model, a robustness study and a latency benchmark show what changes on the way from a
notebook result to an inspection station. A [detector](#detection) also marks where the defects are
and runs in PyTorch, ONNX Runtime and TensorRT.

The case study with context and results is on [my portfolio](https://portfolio.bennybotsch.workers.dev/en/projects/surface-defect-inspection/).

## Contents

- [Overview](#overview)
  - [Results at a glance](#results-at-a-glance)
- [How it works](#how-it-works)
  - [Data split](#data-split) · [Design](#design)
- [Installation](#installation)
- [Usage](#usage)
  - [Train and evaluate](#train-and-evaluate) ·
    [Seeds, figures and studies](#seeds-figures-and-studies) · [Detector](#detector) ·
    [C++ classifier](#c-classifier) · [Browser demo](#browser-demo)
- [Results](#results)
  - [Classification](#classification) · [Detection](#detection) ·
    [What the model looks at](#what-the-model-looks-at) · [Robustness](#robustness) ·
    [Runtimes](#runtimes)
- [Limits](#limits)
- [Project layout](#project-layout)
- [Development](#development)
- [Roadmap](#roadmap)
- [Data and citation](#data-and-citation)
- [License](#license)

## Overview

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/samples-dark.webp">
  <img alt="Three test images for each of the six NEU-DET classes: crazing, inclusion, patches, pitted surface, rolled-in scale and scratches" src="docs/figures/samples.webp">
</picture>

Three test images for each of the six classes: crazing, inclusion, patches, pitted surface,
rolled-in scale and scratches.

### Results at a glance

Test split of 180 images (30 per class). Each model was chosen by validation macro F1. Many NEU-DET
images show the same place on the strip, so this project uses [its own split](#data-split), which
keeps all images with a detected overlap together.

| Model | Test accuracy | Macro F1 | Model size | CPU latency |
| --- | ---: | ---: | ---: | ---: |
| HOG + linear SVM | 0.611 | 0.599 | n/a | n/a |
| ResNet18, mean ± std over seeds 0, 1 and 2 | 0.996 ± 0.006 | 0.996 ± 0.006 | 44.8 MB | 19.4 ms |
| ResNet18 seed 0, ONNX Runtime FP32 | 1.000 | 1.000 | 44.7 MB | 6.1 ms |
| ResNet18 seed 0, ONNX Runtime INT8 | 1.000 | 1.000 | 11.3 MB | 4.6 ms |

Latency is the median for one image at batch size 1, including preprocessing, on a desktop Intel
CPU (Comet Lake, 6 threads). The PyTorch figure is for the same model in eager mode. Every number
in this README comes from a file in [results/](results/), and every figure from an `sdi` command
(see [Usage](#usage)).

## How it works

```mermaid
flowchart LR
    data["NEU-DET<br/>pinned revision,<br/>SHA-256 checked"] --> split["Split without<br/>overlapping images"]
    split --> pre["Preprocessing<br/>grey, 224 x 224"]
    pre --> svm["HOG + linear SVM"]
    pre --> resnet["ResNet18<br/>fine-tuned"]
    resnet --> onnx["ONNX<br/>opset 13"]
    onnx --> ort["ONNX Runtime FP32"]
    onnx --> int8["Static INT8<br/>quantisation"] --> ortq["ONNX Runtime INT8"]
    onnx --> cpp["C++ classifier<br/>OpenCV DNN"]
```

### Data split

The release of the dataset comes with a random split. Many of its images are shifted crops of the
same strip, though, and some appear again turned by a multiple of 90 degrees or under another class.
In that split 153 of the 180 test images show a place that is also in a training or validation
image, so its test accuracy partly rewards remembering.

`sdi split` compares all images, also across classes, at every shift and quarter turn by their
grain. Another 24 pairs that this comparison misses, most of them dark or smooth images, were found
by eye and are listed in `src/sdi/splits/pairs.txt`. Overlapping images are joined into groups, 527
for the 1797 images, and each group goes into one split as a whole. The 13 groups above 13 images,
583 images together, always go to training, so that one strip cannot dominate a held-out class. The
lists are in `src/sdi/splits/`, the counts per class in [results/split.md](results/split.md).

All numbers in this README are from the new split, unless a sentence names the split of the release.
There the ResNet18 had reached the same 0.996 ± 0.006 over the three seeds and the baseline 0.644
(`results/` at commit `9079c89`). Both scores of the ResNet18 are at the ceiling, so they cannot
show how much the overlap had helped it.

### Design

- **Data.** The images come from the cleaned release
  [`KeenForgeAI/NEU-DET-corrected`](https://huggingface.co/datasets/KeenForgeAI/NEU-DET-corrected),
  which removes duplicate images. The revision is pinned in `src/sdi/dataset.py`, so every run sees
  the same files. The [split](#data-split) is this project's own, with 1437 training images and 180
  each for validation and test.
- **Model.** ResNet18 with ImageNet weights. The images are greyscale, so the first convolution
  takes one channel, with its pretrained weights summed over the three colour channels. That
  gives a grey image the same response the RGB version would get.
- **Augmentation.** Horizontal and vertical flips plus a mild brightness and contrast change. No
  90-degree rotations, because scratches and rolled-in scale follow the rolling direction. By
  default each image also gets Gaussian blur, noise and JPEG compression with a probability of 0.3
  each.
- **Model selection** uses the validation split only.
- **ONNX.** Exported at opset 13 with a softmax head and a dynamic batch size. The exporter's
  `Identity` nodes are removed afterwards, because OpenCV 4.6 DNN (the Ubuntu 24.04 package)
  cannot import them. A test guards against that.
- **Parity.** `src/sdi/preprocess.py` and `cpp/src/classifier.cpp` implement the same resize and
  normalisation. `sdi parity-fixture` writes an untrained model, a synthetic image and the
  probabilities Python computes, so the C++ test needs neither the dataset nor a trained model.
  The C++ probabilities match ONNX Runtime to within 7.5e-8, and the test fails above 1e-5. It
  also checks itself: six plausible porting errors (nearest or area interpolation, the red channel
  constants, no normalisation, swapped axes, resizing in float) must each exceed the tolerance.
  The earlier tolerance of 1e-4 let resizing in float pass at 5.4e-5.
- **INT8.** The softmax stays in float, so the quantised model still returns probabilities. The
  weights use 7 bits, because 8-bit weights saturate the U8S8 kernel on CPUs without VNNI.
  Calibration never reads the test split.
- **Reproducible reports.** Results are written as JSON first. `sdi report` renders the Markdown
  tables from the JSON, and CI fails when the two disagree. Figures are rendered for light and dark
  pages from the same files.

## Installation

You need Git and [uv](https://docs.astral.sh/uv/). On Windows the CUDA 12.6 build of PyTorch is
installed, on Linux the CPU build.

```sh
git clone https://github.com/BenBotsch/SurfaceDefectInspection.git
cd SurfaceDefectInspection
uv sync
uv run sdi download        # NEU-DET at a pinned revision, every image checked against its SHA-256
```

Two parts need more:

| Part | Requirement |
| --- | --- |
| TensorRT | Windows, a CUDA GPU and `uv sync --group tensorrt` |
| C++ classifier | CMake and OpenCV 4 with the DNN module (`libopencv-dev` on Ubuntu 24.04), or Docker |

## Usage

### Train and evaluate

```sh
uv run sdi split --check   # src/sdi/splits/ still matches the images, slow without a GPU
uv run sdi baseline        # HOG + linear SVM -> results/baseline.{json,md}
uv run sdi train           # ResNet18 with corruption augmentation (--no-corruption-augmentation to switch off)
                           # -> runs/model.pt, runs/history.json, runs/config.json
uv run sdi evaluate        # PyTorch and ONNX Runtime on the test split -> results/
uv run sdi export          # runs/model.onnx for the C++ classifier
```

### Seeds, figures and studies

```text
uv run sdi train --seed 1 --run-dir runs/seed1
uv run sdi train --seed 2 --run-dir runs/seed2
uv run sdi seeds runs runs/seed1 runs/seed2    # -> results/seeds.{json,md}, results/seeds/
uv run sdi figures                             # -> docs/figures/, light and dark, SVG/WebP + PNG
uv run sdi gradcam                             # -> docs/figures/gradcam.webp
uv run figkit check docs/figures docs/figures/page  # pairs, transparency and file sizes
uv run sdi robustness                          # -> results/robustness.{json,md}, figure
uv run sdi benchmark                           # INT8 model, -> results/benchmark.{json,md}
uv run sdi report --check                      # results/*.md still match results/*.json
```

### Detector

```text
uv sync --group tensorrt
uv run sdi detect-train                        # -> runs/detector
uv run sdi detect-train --seed 1 --run-dir runs/detector1
uv run sdi detect-train --seed 2 --run-dir runs/detector2
uv run sdi detect-evaluate runs/detector runs/detector1 runs/detector2  # -> results/detection.{json,md}
uv run sdi detect-benchmark                    # -> results/detection_benchmark.{json,md}
```

### C++ classifier

```text
uv run sdi parity-fixture /tmp/fixture
cmake -S cpp -B build -DSDI_FIXTURE=/tmp/fixture
cmake --build build -j
ctest --test-dir build --output-on-failure
build/sdi-classify runs/model.onnx image.jpg ...
build/sdi-classify --bench 200 runs/model.onnx image.jpg
```

Or in a container, exactly as in CI, and with the benchmark row of the table in [Runtimes](#runtimes):

```text
docker build -t sdi-cpp -f cpp/Dockerfile .
docker run --rm -v "$PWD/runs:/runs:ro" -v "$PWD/data:/data:ro" sdi-cpp \
    build/sdi-classify --bench 200 /runs/model.onnx /data/neu-det/images/train/inclusion_259.jpg \
    > results/benchmark_cpp.json
uv run sdi benchmark
```

### Browser demo

[The demo](https://benbotsch.github.io/SurfaceDefectInspection/) runs the INT8 model in the browser
with `onnxruntime-web`, so an image never leaves the computer. A canvas resizes differently from
OpenCV, so [web/src/preprocess.ts](web/src/preprocess.ts) repeats OpenCV's fixed-point resize. CI
checks it byte by byte against `cv2.resize`, compares the probabilities of six sample images with
ONNX Runtime in Python and fails when the Python preprocessing changes without the fixtures.

The demo knows the six classes only. It assigns one of them to any picture, also to steel without a
defect. Parity is checked for greyscale files. See [web/README.md](web/README.md) to run it.

## Results

### Classification

The confusion matrices show where the two models differ. The baseline recognises only 10 of 30
patches and 14 of 30 pitted surfaces, which HOG describes badly. The ResNet18 makes no error on the
test split with seeds 0 and 1 and two with seed 2, which takes a pitted surface and a scratch for
inclusions. No error among 180 images does not mean that the model is perfect. The Wilson interval
still reaches down to 0.979.

<p><strong>ResNet18 misclassifies 0 of 180 test images, the baseline 70.</strong> Row-normalised confusion matrices on the test split, rows are the true class, columns the predicted one.</p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/page/confusion.en-dark.svg">
  <img src="docs/figures/page/confusion.en.svg" alt="Two row-normalised confusion matrices for the six classes: HOG + linear SVM with accuracy 0.611 and many entries off the diagonal, ResNet18 with accuracy 1.000 and 0 of 180 images off the diagonal.">
</picture>

<p><strong>ResNet18 gains most on patches.</strong> F1 per class on the test split, largest gain on top.</p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/page/per_class_f1.en-dark.svg">
  <img src="docs/figures/page/per_class_f1.en.svg" alt="Dumbbell chart of the F1 per class. HOG + linear SVM ranges from 0.41 for patches to 0.82 for rolled-in scale, ResNet18 from 1.00 to 1.00.">
</picture>

Training is short. Seeds 0 and 2 first reach a validation F1 of 1.0 after epoch 6 and seed 1 after
epoch 10. Later epochs vary between 0.972 and 1.0. The first epoch with the best validation F1 is
kept, so the validation split no longer tells the later epochs apart. The seed-0 model of epoch 6 is
the one behind the ONNX, INT8, Grad-CAM and robustness results.

<p><strong>Every seed reaches its best validation F1 by epoch 10.</strong> Mean of 3 seeds as a line, lowest to highest seed as a band.</p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/page/training.en-dark.svg">
  <img src="docs/figures/page/training.en.svg" alt="Two line charts over 15 epochs for 3 seeds: the training loss on a log scale falls from 0.23 to 0.0037, the validation macro F1 reaches 1.000.">
</picture>

### Detection

The classifier assigns one class to a whole image. NEU-DET also has a bounding box for every defect,
so a second model finds and names each defect. It is an FCOS detector with a ResNet18 feature
pyramid, trained for 30 epochs on the same [split](#data-split).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/detections-dark.webp">
  <img alt="One test image per class, with the labelled boxes above and the boxes found by the detector below. Scratches match well. Most other classes get additional overlapping boxes, crazing and rolled-in scale the most" src="docs/figures/detections.webp">
</picture>

Upper row: the labels. Lower row: the detector.

| Class | Boxes | AP50 | AP50-95 |
| --- | ---: | ---: | ---: |
| crazing | 70 | 0.296 ± 0.023 | 0.086 ± 0.008 |
| inclusion | 71 | 0.754 ± 0.019 | 0.386 ± 0.031 |
| patches | 104 | 0.906 ± 0.004 | 0.515 ± 0.008 |
| pitted_surface | 47 | 0.685 ± 0.034 | 0.314 ± 0.020 |
| rolled-in_scale | 60 | 0.541 ± 0.015 | 0.182 ± 0.016 |
| scratches | 52 | 0.877 ± 0.055 | 0.309 ± 0.045 |
| **all** | 404 | **0.676 ± 0.014** | **0.299 ± 0.012** |

Detection is far from saturated, unlike the classification. Patches and scratches are found
reliably at an IoU of 0.5. Crazing is the weak class. It covers the surface without a clear border,
and in the figure the detector places several overlapping boxes where the label has one. Pitted
surface and rolled-in scale show the same, patches and inclusions to a lesser degree. The low
AP50-95 says that many boxes are roughly right but not tight.

These numbers cannot be compared with NEU-DET results on other splits, because the random split of
the release has overlapping images in training and test.

Only the network runs in the runtime. Thresholding and non-maximum suppression are shared NumPy
code, so each runtime can be checked with the average precision of the whole test split (seed 0):

| Runtime | Device | AP50 | AP50-95 | Model size | Median latency | p95 latency |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ONNX Runtime FP32 | Intel Core (Comet Lake), 6 threads | 0.667 | 0.289 | 76.6 MB | 40.31 ms | 55.53 ms |
| PyTorch CUDA FP32 | NVIDIA Quadro RTX 4000 | 0.667 | 0.289 | 76.5 MB | 18.72 ms | 23.30 ms |
| TensorRT FP32 | NVIDIA Quadro RTX 4000 | 0.667 | 0.289 | 132.2 MB | 10.15 ms | 10.41 ms |
| TensorRT FP16 | NVIDIA Quadro RTX 4000 | 0.666 | 0.290 | 43.1 MB | 8.87 ms | 9.74 ms |

TensorRT keeps the average precision and takes about half the time of PyTorch on the same card. The
times include preprocessing, the copies to and from the card and non-maximum suppression. The table
shows the first of three rounds on a quiet machine. The medians of the three rounds were 10.1 to
10.2 ms for FP32 and 8.8 to 8.9 ms for FP16, so FP16 saves a little over one millisecond. The two
repeat rounds have no file in `results/`. TensorRT 11 takes the precision from the ONNX graph, so
FP16 is chosen at export, and the decoding of the boxes stays in FP32.

### What the model looks at

Grad-CAM ([Selvaraju et al., 2017](https://arxiv.org/abs/1610.02391)) weights the activations of
the last residual stage by the gradient of the class score. Brighter regions in the lower row
raised the score of the predicted class. The figure shows one test image per class. The seed-0 model
makes no error on the test split, so there is no misclassified image to show. For inclusion, pitted
surface, rolled-in scale and scratches the brightest region lies on or next to a part of the defect,
for scratches only on the left line. For patches it covers the upper left spot and the bright
surface around it, but hardly the large one below. For crazing it marks one side of a pattern that
fills the whole image.

<p><strong>Where ResNet18 looks.</strong> Images: NEU surface defect database (K. Song and Y. Yan, 2013), cleaned release KeenForgeAI/NEU-DET-corrected, CC BY 4.0. Downsized, Grad-CAM overlays added.</p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/page/gradcam.en-dark.webp">
  <img src="docs/figures/page/gradcam.en.webp" alt="6 test images from NEU-DET, each above the same image with its Grad-CAM map: one correctly classified image per class with its probability. The model misclassifies no test image.">
</picture>

### Robustness

The test images were corrupted at five levels each by eight corruptions: Gaussian noise,
Gaussian blur, a brightness offset, reduced contrast and JPEG compression, which the training
augmentation also applies (blur, noise and JPEG; see [Design](#design)), and motion blur, speckle
noise and a gamma change, which training never sees. Level 0 is the clean image, and the noise is
seeded, so every model sees the same corrupted images.

<p><strong>Under corruption, ResNet18 falls from 1.000 to as low as 0.383.</strong> Test accuracy over 5 levels of 8 corruptions, the first level is the unchanged image.</p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/page/robustness.en-dark.svg">
  <img src="docs/figures/page/robustness.en.svg" alt="8 line charts, one each for Gaussian noise, Gaussian blur, brightness, contrast, JPEG, motion blur, speckle noise and gamma, with the test accuracy of HOG + linear SVM, ResNet18 and ResNet18 INT8 over 5 levels. Every curve ends lower than it starts, ResNet18 from 1.000 to as low as 0.383.">
</picture>

The ResNet18 tolerates mild forms of the corruptions it was trained on: a blur of 1 pixel, JPEG at
quality 25 and noise of 10 grey levels leave its accuracy at 0.994, 0.994 and 0.967. Strong
corruption breaks it. It drops to 0.672 at a noise of 30 grey levels, to 0.550 at JPEG quality 5 and
to 0.383 at a contrast factor of 0.2, which is no better than the baseline. A brightness offset of
100 leaves 0.794. Of the three corruptions that training never sees, weak speckle noise and gamma
cost some accuracy (0.972 at sigma 0.1, 0.917 at exponent 1.6), strong ones much more (0.683 at
sigma 0.3 and at exponent 2.5). Motion blur leaves 0.811 at a length of 5 pixels and 0.539 at 15.
The INT8 model stays within four points of the float model.

These curves belong to the one training run of seed 0. Other runs may react differently to corrupted
images, even with the same accuracy on clean ones.

An earlier INT8 model collapsed on bright images, to 0.250 at an offset of 100 on the split of the
release. The cause was not the calibration images but the 8-bit weights, which saturate the U8S8
kernel on CPUs without VNNI. Quantising the weights to 7 bits removed it. The full table is in
[results/robustness.md](results/robustness.md).

### Runtimes

The same image through every runtime on the same machine, 200 timed calls after 20 warm-up calls (10
for the C++ classifier).

| Runtime | Device | Test accuracy | Model size | Median latency | p95 latency |
| --- | --- | ---: | ---: | ---: | ---: |
| PyTorch | Intel Core (Comet Lake), 6 threads | 1.000 | 44.8 MB | 19.44 ms | 22.31 ms |
| PyTorch | NVIDIA Quadro RTX 4000 | 1.000 | 44.8 MB | 3.42 ms | 4.56 ms |
| ONNX Runtime FP32 | Intel Core (Comet Lake), 6 threads | 1.000 | 44.7 MB | 6.07 ms | 8.13 ms |
| ONNX Runtime INT8 | Intel Core (Comet Lake), 6 threads | 1.000 | 11.3 MB | 4.62 ms | 5.63 ms |
| OpenCV DNN (C++) | same CPU, Docker on WSL2, 12 threads | n/a | 44.7 MB | 12.23 ms | 14.64 ms |

INT8 quantisation is static, with per-channel 7-bit weights in the QDQ format, and calibrated on the
first 20 training images of each class. Percentile calibration was chosen over min-max and entropy
calibration on the validation split of the release. The C++ classifier runs in a Linux container
under WSL2 with the OpenCV 4.6 package of Ubuntu 24.04, so its time is only roughly comparable to
the native Windows runs. It loads the FP32 model only, because the importer of OpenCV 4.6 DNN fails
on the `DequantizeLinear` nodes of the quantised graph. The table is generated as
[results/benchmark.md](results/benchmark.md).

The pipeline does not measure the test accuracy of the C++ classifier, hence n/a. A separate one-off
run sent all 180 test images through the C++ preprocessing and the current model. It predicted the
same class as ONNX Runtime for every image, and the probability of that class agreed to the four
decimals that `sdi-classify` prints. This run has no file in `results/`.

## Limits

NEU-DET is close to saturated for classification, also without overlapping images. One test image is
worth 0.6 points of accuracy, and the seeds differ by at most two images, which is no evidence that
one run is better. The Wilson interval of each accuracy is in the header of its file in
[results/](results/). It treats the 180 images as independent, but they come from 67 groups of
overlapping images, so the real uncertainty is larger.

The split has limits of its own. It only recognises images that share an area. Two neighbouring
sections of the same long scratch share none and can still be in different splits, and overlaps
whose grain is lost in the JPEG compression can remain beyond the 24 pairs found by eye. The large
groups are only in training, so validation and test show places with few crops, and the 30 validation
images of scratches come from only 6 groups. The corruption
augmentation, the 7-bit weights and the calibration method were also chosen earlier, with the split
of the release. Its images are now spread over all three splits, so the new test split did not take
part in choosing an epoch but is not untouched by these decisions.

The data is also easier than production inspection, because every image is a 200 x 200 crop that
shows a single defect class. The baseline shows why learned features matter here. It does not show
that the model would hold up on a different line, camera or defect mix. The robustness study points
the same way. The model tolerates mild corruption but loses accuracy under motion
blur, strong noise and low contrast, and the INT8 copy depends on the CPU it runs on. A deployment
would need data from that line, augmentation that matches its conditions and images without a
defect, which neither the classifier nor the detector has seen.

## Project layout

```text
src/sdi/           dataset, split without overlap, preprocessing, baseline, model, training,
                   metrics, ONNX export, INT8, Grad-CAM, robustness, benchmark, detector,
                   TensorRT, figures, CLI
src/sdi/splits/    image names of the training, validation and test split
tests/             pytest
cpp/               C++ classifier with a benchmark mode, parity test, CMake, Dockerfile
results/           split, metrics, predictions, per-seed results, robustness, detection and
                   benchmark tables
docs/figures/      README figures, light and dark, transparent for other web pages
web/               browser demo in TypeScript with onnxruntime-web
```

[MODEL_CARD.md](MODEL_CARD.md) summarises intended use, data, metrics and limits of the model.

## Development

```sh
uv run pytest              # unit tests, ONNX parity, a training smoke test on synthetic images
uv run pre-commit install  # ruff, clang-format and figkit check before every commit
```

The rules for contributors and coding agents are in [AGENTS.md](AGENTS.md).

## Roadmap

- Augmentation against motion blur, which the current augmentation does not transfer to.
- A GitHub release that ships the FP32 ONNX model too.

## Data and citation

The full dataset is not part of this repository, and `sdi download` fetches it. The figures in
`docs/figures/` show a small number of downsized images from the cleaned release
[`KeenForgeAI/NEU-DET-corrected`](https://huggingface.co/datasets/KeenForgeAI/NEU-DET-corrected),
which is published under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original
database has no stated licence. If you use the data, cite the original work:

> K. Song and Y. Yan, "A noise robust method based on completed local binary patterns for
> hot-rolled steel strip surface defects," Applied Surface Science, vol. 285, pp. 858-864, 2013.

## License

MIT, see [LICENSE](LICENSE).
