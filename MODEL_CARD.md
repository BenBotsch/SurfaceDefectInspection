# Model card: ResNet18 for NEU-DET surface defects

## Model

A ResNet18 with ImageNet weights, fine-tuned to sort a greyscale image of a hot-rolled steel strip
into one of six defect classes. The first convolution takes one channel, with its pretrained
weights summed over the colour channels. The model takes a 224 x 224 image normalised with the
ImageNet grey mean and standard deviation and returns softmax probabilities. It is distributed as
PyTorch weights (`runs/model.pt`), as ONNX at opset 13 (`runs/model.onnx`) and as a statically
quantised INT8 ONNX model (`runs/model_int8.onnx`). The weights are not part of the repository.
`sdi train` produces them in about two minutes on an RTX 3050, and `sdi export` and
`sdi benchmark` write the ONNX and INT8 models.

## Intended use

The model is a reference for a reproducible pipeline from training to C++ inference, and for
studying how a defect classifier behaves under quantisation and image corruption. It is meant for
research and teaching on NEU-DET or images that are close to it.

It is not meant to make accept or reject decisions on a production line. It has only seen one
dataset from one source, it classifies whole crops that each contain one defect, and it cannot say
that an image shows no defect at all, because there is no such class.

## Data

[`KeenForgeAI/NEU-DET-corrected`](https://huggingface.co/datasets/KeenForgeAI/NEU-DET-corrected)
at a pinned revision, a cleaned release of the NEU surface defect database (Song and Yan, 2013)
without duplicate images. It has 1797 greyscale images of 200 x 200 pixels in six classes (crazing,
inclusion, patches, pitted surface, rolled-in scale, scratches).

Many of the images show the same place on the strip, shifted or turned. In the split of the release
153 of the 180 test images overlap a training or validation image. This model therefore uses a
seeded split of its own, in which images with a detected overlap are always in the same part: 1437
images for training and 30 per class each for validation and test. The 180 test images come from 67
groups of overlapping images. Groups above 13 images, 583 images in total, are only in the training
split. [results/split.md](results/split.md) has the counts per class.

Training uses flips, a brightness and contrast change of up to 15 grey levels and 15 %, and with a
probability of 0.3 each Gaussian blur, noise and JPEG compression.

## Evaluation

The first epoch with the best validation macro F1 is kept. That is epoch 6 for seeds 0 and
2 and epoch 10 for seed 1. Numbers are for the 180 test images.

| Model | Test accuracy | Macro F1 |
| --- | ---: | ---: |
| HOG + linear SVM baseline | 0.611 | 0.599 |
| ResNet18, mean ± std over seeds 0, 1 and 2 | 0.996 ± 0.006 | 0.996 ± 0.006 |
| ResNet18 seed 0, ONNX Runtime INT8 | 1.000 | 1.000 |

One test image is worth 0.6 points of accuracy. Seeds 0 and 1 make no error on the test split,
seed 2 takes a pitted surface and a scratch for inclusions, so the seeds cannot be ranked. The
Wilson interval of an errorless run still reaches down to 0.979, and it treats the images as
independent, which overlapping images are not.
Per-class metrics, confusion matrices and predictions are in [results/](results/).

## Robustness

The model tolerates mild forms of the corruptions it was trained on: a blur of 1 pixel, JPEG at
quality 25 and Gaussian noise of 10 grey levels leave the float model at 0.994, 0.994 and 0.967.
Strong corruption breaks it: 0.672 at a noise of 30 grey levels, 0.383 at a contrast factor of 0.2
and 0.550 at JPEG quality 5. Motion blur, which training never sees, brings it to 0.811 at a length
of 5 pixels and 0.539 at 15. The INT8 model stays within four points of the float model. The numbers
are from seed 0 only, and other training runs may differ on corrupted images.
[results/robustness.md](results/robustness.md) has every level.

## Limits

The test split comes from the same source and the same acquisition as the training data, so the
accuracy says nothing about another plant, camera or lighting. NEU-DET is close to saturated, and
the scores are likely higher than a production task would give. The INT8 model was calibrated on
unmodified training images, and it should be recalibrated on images that represent the target
conditions before it is used elsewhere. Its 7-bit weights avoid saturation on CPUs without VNNI.

The split keeps images that are known to share an area in the same part. Neighbouring sections of
the same long scratch can still be in different parts, and some overlaps may be undetected. The
corruption augmentation, the 7-bit weights and the calibration method were chosen earlier with the
split of the release, so the test images are not untouched by these decisions.

## Licence

The code is under the MIT licence. The cleaned dataset release is under CC BY 4.0, and the
original database has no stated licence. Cite the original work when using the data:
K. Song and Y. Yan, "A noise robust method based on completed local binary patterns for hot-rolled
steel strip surface defects," Applied Surface Science, vol. 285, pp. 858-864, 2013.
