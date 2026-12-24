<div align="center">

# Surface Defect Inspection

**Steel surface defects, classified the same way in PyTorch, ONNX Runtime and C++.**

[![CI](https://github.com/BenBotsch/SurfaceDefectInspection/actions/workflows/ci.yml/badge.svg)](https://github.com/BenBotsch/SurfaceDefectInspection/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-3776ab)
![C++17](https://img.shields.io/badge/C%2B%2B-17-00599c)
![ONNX opset 13](https://img.shields.io/badge/ONNX-opset%2013-005ced)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

[Results](#results-at-a-glance) · [Pipeline](#pipeline) · [Quick start](#quick-start) ·
[Limits](#what-these-numbers-do-and-do-not-say) · [Model card](MODEL_CARD.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/samples-dark.webp">
  <img alt="Three test images for each of the six NEU-DET classes: crazing, inclusion, patches, pitted surface, rolled-in scale and scratches" src="docs/figures/samples.webp">
</picture>

</div>

Classifies hot-rolled steel surface defects on the NEU surface defect database (NEU-DET) into six
classes, from a classical HOG + linear SVM baseline to a fine-tuned ResNet18. The model is exported
to ONNX and runs in three places that must agree: PyTorch, ONNX Runtime and a small C++ classifier
built on OpenCV DNN, which has its own preprocessing and a parity test against Python. An INT8 copy
of the model, a robustness study and a latency benchmark show what changes on the way from a
notebook result to an inspection station.

The case study with context and results is on [my portfolio](https://portfolio.bennybotsch.workers.dev/en/projects/surface-defect-inspection/).

## Results at a glance

Test split of 180 images (30 per class). Each model was chosen by validation macro F1, and the test
split was read only for these numbers.

| Model | Test accuracy | Macro F1 | Model size | CPU latency |
| --- | ---: | ---: | ---: | ---: |
| HOG + linear SVM | 0.644 | 0.620 | n/a | n/a |
| ResNet18, mean ± std over seeds 0, 1 and 2 | 0.996 ± 0.006 | 0.996 ± 0.006 | 44.8 MB | 21.6 ms |
| ResNet18 seed 0, ONNX Runtime FP32 | 1.000 | 1.000 | 44.7 MB | 9.4 ms |
| ResNet18 seed 0, ONNX Runtime INT8 | 1.000 | 1.000 | 11.3 MB | 4.8 ms |

Latency is the median for one image at batch size 1, including preprocessing, on a desktop Intel
CPU (Comet Lake, 6 threads). The PyTorch figure is for the same model in eager mode. Every number
in this README comes from a file in [results/](results/), and every figure from an `sdi` command
(see [Quick start](#quick-start)).

## Pipeline

```mermaid
flowchart LR
    data["NEU-DET<br/>pinned revision,<br/>SHA-256 checked"] --> pre["Preprocessing<br/>grey, 224 x 224"]
    pre --> svm["HOG + linear SVM"]
    pre --> resnet["ResNet18<br/>fine-tuned"]
    resnet --> onnx["ONNX<br/>opset 13"]
    onnx --> ort["ONNX Runtime FP32"]
    onnx --> int8["Static INT8<br/>quantisation"] --> ortq["ONNX Runtime INT8"]
    onnx --> cpp["C++ classifier<br/>OpenCV DNN"]
```

## Quick start

Needs [uv](https://docs.astral.sh/uv/). On Windows the CUDA 12.6 build of PyTorch is installed, on
Linux the CPU build.

```text
uv sync
uv run sdi download        # NEU-DET at a pinned revision, every image checked against its SHA-256
uv run sdi baseline        # HOG + linear SVM -> results/baseline.{json,md}
uv run sdi train           # ResNet18 with corruption augmentation (--no-corruption-augmentation to switch off)
                           # -> runs/model.pt, runs/history.json, runs/config.json
uv run sdi evaluate        # PyTorch and ONNX Runtime on the test split -> results/
uv run sdi export          # runs/model.onnx for the C++ classifier
uv run pytest              # unit tests, ONNX parity, a training smoke test on synthetic images
uv run pre-commit install  # ruff, clang-format and figkit check before every commit
```

The multi-seed table, the figures and the studies above:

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

The C++ classifier needs CMake and OpenCV 4 with the DNN module (`libopencv-dev` on Ubuntu 24.04):

```text
uv run sdi parity-fixture /tmp/fixture
cmake -S cpp -B build -DSDI_FIXTURE=/tmp/fixture
cmake --build build -j
ctest --test-dir build --output-on-failure
build/sdi-classify runs/model.onnx image.jpg ...
build/sdi-classify --bench 200 runs/model.onnx image.jpg
```

Or in a container, exactly as in CI, and with the benchmark row of the table above:

```text
docker build -t sdi-cpp -f cpp/Dockerfile .
docker run --rm -v "$PWD/runs:/runs:ro" -v "$PWD/data:/data:ro" sdi-cpp \
    build/sdi-classify --bench 200 /runs/model.onnx /data/neu-det/images/test/crazing_101.jpg \
    > results/benchmark_cpp.json
uv run sdi benchmark
```

## Results

The confusion matrices show where the two models differ. The baseline mixes up the three texture
classes crazing, patches and pitted surface, which HOG describes badly. The ResNet18 of seed 0
makes no error on the test split, and the seed with the lowest accuracy (seed 2) makes two.

<p><strong>ResNet18 misclassifies 0 of 180 test images, the baseline 64.</strong> Row-normalised confusion matrices on the test split, rows are the true class, columns the predicted one.</p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/page/confusion.en-dark.svg">
  <img src="docs/figures/page/confusion.en.svg" alt="Two row-normalised confusion matrices for the six classes: HOG + linear SVM with accuracy 0.644 and many entries off the diagonal, ResNet18 with accuracy 1.000 and 0 images off the diagonal.">
</picture>

<p><strong>ResNet18 gains most on pitted surface.</strong> F1 per class on the test split, largest gain on top.</p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/page/per_class_f1.en-dark.svg">
  <img src="docs/figures/page/per_class_f1.en.svg" alt="Dumbbell chart of the F1 per class. HOG + linear SVM ranges from 0.42 for pitted surface to 0.84 for scratches, ResNet18 from 1.00 to 1.00.">
</picture>

Training is short. The validation F1 of all three seeds reaches 1.0 within six epochs, with a
single dip afterwards in seed 0, and the first epoch with the best validation F1 is kept.

<p><strong>Every seed reaches its best validation F1 by epoch 6.</strong> Mean of 3 seeds as a line, lowest to highest seed as a band.</p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/page/training.en-dark.svg">
  <img src="docs/figures/page/training.en.svg" alt="Two line charts over 15 epochs for 3 seeds: the training loss on a log scale falls from 0.24 to 0.0052, the validation macro F1 reaches 1.000.">
</picture>

## What the model looks at

Grad-CAM ([Selvaraju et al., 2017](https://arxiv.org/abs/1610.02391)) weights the activations of
the last residual stage by the gradient of the class score. Brighter regions in the lower row
raised the score of the predicted class. The figure shows one correctly classified test image
per class, each with a probability of 1.00 at two digits. For crazing, inclusion, patches and
scratches the map lies on the defect. For pitted surface it lies on the lower part of the pitted
area, and for rolled-in scale it covers a wide region of the surface. The seed-0 model makes no test
error, so there are no misclassified examples to inspect.

<p><strong>Where ResNet18 looks.</strong> Images: NEU surface defect database (K. Song and Y. Yan, 2013), cleaned release KeenForgeAI/NEU-DET-corrected, CC BY 4.0. Downsized, Grad-CAM overlays added.</p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/page/gradcam.en-dark.webp">
  <img src="docs/figures/page/gradcam.en.webp" alt="6 test images from NEU-DET, each above the same image with its Grad-CAM map: one correctly classified image per class with its probability and the 0 misclassified images with their true and predicted class.">
</picture>

## Robustness

The test images were corrupted at five levels each by eight corruptions: Gaussian noise,
Gaussian blur, a brightness offset, reduced contrast and JPEG compression, which the training
augmentation also applies (blur, noise and JPEG; see [Design](#design)), and motion blur, speckle
noise and a gamma change, which training never sees. Level 0 is the clean image, and the noise is
seeded, so every model sees the same corrupted images.

<p><strong>Under corruption, ResNet18 falls from 1.000 to as low as 0.356.</strong> Test accuracy over 5 levels of 8 corruptions, the first level is the unchanged image.</p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/page/robustness.en-dark.svg">
  <img src="docs/figures/page/robustness.en.svg" alt="8 line charts, one each for Gaussian noise, Gaussian blur, brightness, contrast, JPEG, motion blur, speckle noise and gamma, with the test accuracy of HOG + linear SVM, ResNet18 and ResNet18 INT8 over 5 levels. Every curve ends lower than it starts, ResNet18 from 1.000 to as low as 0.356.">
</picture>

The ResNet18 holds up well against the corruptions it was trained on: noise of 10 grey levels,
a blur of 1 pixel and JPEG at quality 25 leave its accuracy at 1.000, 0.994 and 1.000. It still
falls under strong corruption: 0.694 at a noise of 30 grey levels, 0.667 at a brightness offset of
100 and 0.356 at a contrast factor of 0.2. Of the three corruptions that training never sees,
speckle noise and gamma cost little (0.894 at sigma 0.2, 0.861 at exponent 2.5), while motion blur
does not transfer: 0.817 at a length of 5 pixels and 0.467 at 15. The INT8 model follows the float
model within a few points under every corruption. Its earlier collapse on bright images (0.250 at
an offset of 100) came from the 8-bit weights saturating the U8S8 kernel on CPUs without VNNI, not
from the calibration images. Quantising the weights to 7 bits removed it, and the INT8 model now
reaches 0.711 at that offset. Calibrating on corrupted images brought nothing in a trial on the
validation split. The full table is in [results/robustness.md](results/robustness.md).

## Runtimes

The same image through every runtime on the same machine, 200 timed calls after 20 warm-up calls.

| Runtime | Device | Test accuracy | Model size | Median latency | p95 latency |
| --- | --- | ---: | ---: | ---: | ---: |
| PyTorch | Intel Core (Comet Lake), 6 threads | 1.000 | 44.8 MB | 21.61 ms | 29.53 ms |
| PyTorch | NVIDIA Quadro RTX 4000 | 1.000 | 44.8 MB | 3.27 ms | 4.18 ms |
| ONNX Runtime FP32 | Intel Core (Comet Lake), 6 threads | 1.000 | 44.7 MB | 9.40 ms | 12.14 ms |
| ONNX Runtime INT8 | Intel Core (Comet Lake), 6 threads | 1.000 | 11.3 MB | 4.76 ms | 6.22 ms |
| OpenCV DNN (C++) | same CPU, Docker on WSL2, 12 threads | n/a | 44.7 MB | 15.92 ms | 18.90 ms |

INT8 quantisation is static, with per-channel 7-bit weights in the QDQ format, and calibrated on the
first 20 training images of each class. Percentile calibration was chosen over min-max and entropy
calibration on the validation split. The C++ classifier runs in a Linux container under WSL2 with
the OpenCV 4.6 package of Ubuntu 24.04, so its time is only roughly comparable to the native
Windows runs. It loads the FP32 model only, because the importer of OpenCV 4.6 DNN fails on the
`DequantizeLinear` nodes of the quantised graph. The table is generated as
[results/benchmark.md](results/benchmark.md).

The pipeline does not measure the test accuracy of the C++ classifier, hence n/a. A separate script
ran an earlier model, trained without corruption augmentation at commit `19773a8`, through the C++
preprocessing on all 180 test images once: it predicted the same class as ONNX Runtime for every
image, and no probability differed by more than 1.1e-6. That check was not repeated for the
current model. The C++ row of the table is the latency measured then.

## What these numbers do and do not say

NEU-DET is close to saturated for classification. The validation F1 reaches 1.0 within six epochs,
and one test image is worth 0.6 points of accuracy. The Wilson interval of each accuracy is in the
header of its file in [results/](results/), and with 180 images it is wide enough that the models
near 1.0 cannot be told apart. The differences between seeds are zero to two
images and are not evidence that one run is better. The data is also easier than production
inspection, because every image is a 200 x 200 crop that shows a single defect class. The baseline
shows why learned features matter here. It does not show that the model would hold up on a
different line, camera or defect mix. The robustness study points the same way. The model
resists the corruptions it was trained on but loses accuracy under motion blur, strong noise and
low contrast, and the INT8 copy depends on the CPU it runs on. A deployment would need data from that
line, augmentation that matches its conditions and a detection or segmentation model instead of a
classifier.

## Design

- **Data.** The images come from the cleaned release
  [`KeenForgeAI/NEU-DET-corrected`](https://huggingface.co/datasets/KeenForgeAI/NEU-DET-corrected),
  which removes duplicate images and fixes a seeded, class-stratified 80/10/10 split. The
  revision is pinned in `src/sdi/dataset.py`, so every run sees the same files.
- **Model.** ResNet18 with ImageNet weights. The images are greyscale, so the first convolution
  takes one channel, with its pretrained weights summed over the three colour channels. That
  gives a grey image the same response the RGB version would get.
- **Augmentation.** Horizontal and vertical flips plus a mild brightness and contrast change. No
  90-degree rotations, because scratches and rolled-in scale follow the rolling direction. By
  default each image also gets Gaussian blur, noise and JPEG compression with a probability of 0.3
  each.
- **Model selection** uses the validation split only. The test split is read once per evaluation.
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

## Layout

```text
src/sdi/           dataset, preprocessing, baseline, model, training, metrics, ONNX export,
                   INT8, Grad-CAM, robustness, benchmark, figures, CLI
tests/             pytest
cpp/               C++ classifier with a benchmark mode, parity test, CMake, Dockerfile
results/           metrics, predictions, per-seed results, robustness and benchmark tables
docs/figures/      README figures, light and dark, transparent for other web pages
```

[MODEL_CARD.md](MODEL_CARD.md) summarises intended use, data, metrics and limits of the model.

## Roadmap

- Detection with the bounding boxes that NEU-DET provides, which matches real inspection better
  than whole-image classification.
- Augmentation against motion blur, which the current augmentation does not transfer to.
- An interactive demo and a GitHub release that ships the ONNX models.

## Data licence and citation

The full dataset is not part of this repository, and `sdi download` fetches it. The figures in
`docs/figures/` show a small number of downsized images from the cleaned release
[`KeenForgeAI/NEU-DET-corrected`](https://huggingface.co/datasets/KeenForgeAI/NEU-DET-corrected),
which is published under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original
database has no stated licence. If you use the data, cite the original work:

> K. Song and Y. Yan, "A noise robust method based on completed local binary patterns for
> hot-rolled steel strip surface defects," Applied Surface Science, vol. 285, pp. 858-864, 2013.

The code is under the [MIT licence](LICENSE).
