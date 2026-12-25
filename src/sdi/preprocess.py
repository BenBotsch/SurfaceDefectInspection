"""Image preprocessing shared by training, ONNX export and the C++ classifier.

``cpp/src/classifier.cpp`` repeats these steps; ``tests/test_model_and_export.py`` and the C++
parity test keep both sides equal.
"""

from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt

SIZE = 224
# Grey-level mean and standard deviation of ImageNet, which the pretrained weights expect.
MEAN = 0.449
STD = 0.226

Image = npt.NDArray[np.uint8]
Tensor = npt.NDArray[np.float32]


def read_gray(path: Path) -> Image:
    """Read an image file as 8-bit greyscale.

    Raises:
        ValueError: If OpenCV cannot read the file.
    """
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"cannot read image {path}")
    return np.asarray(image, dtype=np.uint8)


def to_tensor(gray: Image) -> Tensor:
    """Resize to ``SIZE`` x ``SIZE`` bilinearly and normalise to a 1 x H x W float tensor."""
    resized = cv2.resize(gray, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
    scaled = resized.astype(np.float32) / np.float32(255)
    normalised = np.asarray((scaled - np.float32(MEAN)) / np.float32(STD), dtype=np.float32)
    return normalised[np.newaxis, :, :]


def augment(gray: Image, rng: np.random.Generator, *, corruptions: bool = False) -> Image:
    """Random flips and a mild brightness and contrast change for training.

    Flips keep the direction of scratches and rolled-in scale along the strip axes; rotations by
    90 degrees would not, so there are none.

    With ``corruptions``, each of blur, Gaussian noise and JPEG compression is added with
    probability :data:`CORRUPTION_PROBABILITY`, in the order of a camera: optics, sensor, codec.
    The random draws for them come after all others, so without the flag the output for a given
    generator state is the same as before the option existed.
    """
    if rng.random() < 0.5:
        gray = np.asarray(cv2.flip(gray, 1), dtype=np.uint8)
    if rng.random() < 0.5:
        gray = np.asarray(cv2.flip(gray, 0), dtype=np.uint8)
    alpha = rng.uniform(0.85, 1.15)
    beta = rng.uniform(-15, 15)
    gray = np.asarray(cv2.convertScaleAbs(gray, alpha=alpha, beta=beta), dtype=np.uint8)
    return degrade(gray, rng) if corruptions else gray


# Strengths of the training corruptions. They stay below the strongest levels of
# ``sdi.robustness``, where the images are mostly unrecognisable even for a person.
CORRUPTION_PROBABILITY = 0.3
BLUR_SIGMA = (0.3, 1.5)
NOISE_SIGMA = (1.0, 10.0)
JPEG_QUALITY = (40, 95)


def degrade(gray: Image, rng: np.random.Generator) -> Image:
    """Blur, noise and JPEG compression, each applied with probability 0.3."""
    if rng.random() < CORRUPTION_PROBABILITY:
        sigma = rng.uniform(*BLUR_SIGMA)
        gray = np.asarray(cv2.GaussianBlur(gray, (0, 0), sigma), dtype=np.uint8)
    if rng.random() < CORRUPTION_PROBABILITY:
        noisy = gray + rng.normal(0, rng.uniform(*NOISE_SIGMA), gray.shape)
        gray = np.clip(np.rint(noisy), 0, 255).astype(np.uint8)
    if rng.random() < CORRUPTION_PROBABILITY:
        quality = int(rng.integers(JPEG_QUALITY[0], JPEG_QUALITY[1] + 1))
        ok, encoded = cv2.imencode(".jpg", gray, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise ValueError("JPEG encoding failed")
        gray = np.asarray(cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE), dtype=np.uint8)
    return gray
