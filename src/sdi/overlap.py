"""Find images that show the same place on the strip, and split the dataset without separating them.

Many NEU-DET images are shifted crops of the same photo, and some are turned as well. A split that
ignores this puts one crop into the training data and the next one into the test data, so the test
accuracy also rewards remembering. This module compares all images at every shift and quarter turn,
adds the pairs in ``splits/pairs.txt`` that were found by eye, joins overlapping images into groups
and gives each group to one split as a whole.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt
import torch

from sdi.dataset import CLASSES, SPLIT_LISTS, SPLITS, DatasetError, Sample, Split
from sdi.preprocess import Image, read_gray

# Two images overlap if the grain of their shared area correlates at least this much. Chance
# matches stay below, also those of parallel scratches.
GRAIN_THRESHOLD = 0.6
# Pairs below the threshold that show the same place, two image names per line, each checked by eye.
# The grain of dark, smooth scratches is lost in the JPEG compression. Comparing the grey values
# instead is no substitute, because similar brightness gradients also match by chance.
PAIR_LIST = SPLIT_LISTS / "pairs.txt"
# Shared areas below this fraction of the image are not compared, chance matches grow there.
MIN_OVERLAP = 0.1
# Images per class in the validation and in the test split, about a tenth of the class each.
HELD_OUT = 30
# A larger group goes to the training split, so one strip cannot dominate a held-out class.
MAX_HELD_OUT_GROUP = 13


def grain(image: Image) -> npt.NDArray[np.float32]:
    """The fine structure of an image with every direction and scale weighted alike.

    Dividing the spectrum by its smoothed magnitude keeps the few strong frequencies of a straight
    scratch from dominating. Otherwise parallel scratches from different places would correlate at
    some shift. A band-pass removes illumination and the noise of the JPEG compression.
    """
    grey = image.astype(np.float32)
    spectrum = np.fft.rfft2(grey - grey.mean())
    magnitude = cv2.blur(np.abs(spectrum), (3, 3))
    radius = np.hypot(np.fft.fftfreq(grey.shape[0])[:, None], np.fft.rfftfreq(grey.shape[1]))
    band = np.exp(-((radius / 0.22) ** 4)) * (1 - np.exp(-((radius / 0.04) ** 4)))
    white = np.fft.irfft2(
        spectrum / (magnitude + 0.02 * magnitude.mean() + 1e-3) * band, s=grey.shape
    )
    return np.asarray((white - white.mean()) / (white.std() + 1e-6), dtype=np.float32)


@dataclass(frozen=True, slots=True)
class _Shifted:
    """Spectra of some images, and mean and variance of the shared area at every shift."""

    spectra: torch.Tensor
    mean: torch.Tensor
    variance: torch.Tensor


class _Shifts:
    """All shifts of two square images against each other, computed with the FFT."""

    def __init__(self, side: int, device: torch.device) -> None:
        self._size = (2 * side, 2 * side)
        self._ones = torch.fft.rfft2(torch.ones(side, side, device=device), s=self._size)
        area = self._back(self._ones * self._ones.conj()).round()
        self._allowed = area >= MIN_OVERLAP * side**2
        self._area = area.clamp(min=1)

    def _back(self, spectrum: torch.Tensor) -> torch.Tensor:
        images: torch.Tensor = torch.fft.irfft2(spectrum, s=self._size)
        return images

    def prepare(self, images: torch.Tensor, *, is_first: bool) -> _Shifted:
        """Everything about one side of the pairs that does not depend on the other side."""
        spectra = torch.fft.rfft2(images, s=self._size)
        mean, energy = (
            self._back(f * self._ones.conj() if is_first else self._ones * f.conj()) / self._area
            for f in (spectra, torch.fft.rfft2(images**2, s=self._size))
        )
        return _Shifted(spectra, mean, (energy - mean**2).clamp(min=0))

    def correlation(self, first: _Shifted, second: _Shifted) -> torch.Tensor:
        """The highest correlation of each pair. An almost flat shared area counts as none."""
        products = self._back(first.spectra * second.spectra.conj()) / self._area
        covariance = products - first.mean * second.mean
        scale = (first.variance * second.variance).clamp(min=1e-6).sqrt()
        usable = (first.variance > 0.05) & (second.variance > 0.05) & self._allowed
        scores: torch.Tensor = torch.where(usable, covariance / scale, 0.0)
        return scores.flatten(1).amax(dim=1)


def similarities(
    images: Sequence[Image],
    device: torch.device | None = None,
    turns: int = 0,
    batch_size: int = 128,
) -> npt.NDArray[np.float32]:
    """How well the grain of each pair of images correlates at its best shift.

    Args:
        images: Square greyscale images of one size.
        device: Where to compute; the CPU if unset.
        turns: Quarter turns applied to the second image of each pair, the one listed later.
        batch_size: Images per step.

    Returns:
        A symmetric matrix with zeros on the diagonal.
    """
    device = device or torch.device("cpu")
    shifts = _Shifts(images[0].shape[0], device)
    count = len(images)
    stack = torch.from_numpy(np.stack([grain(image) for image in images])).to(device)
    turned = torch.rot90(stack, turns, (1, 2))
    result = np.zeros((count, count), dtype=np.float32)
    for start in range(0, count, batch_size):
        others = shifts.prepare(turned[start : start + batch_size], is_first=False)
        for i in range(min(start + batch_size, count)):
            one = shifts.prepare(stack[i : i + 1], is_first=True)
            best = shifts.correlation(one, others)
            result[i, start : start + batch_size] = best.cpu().numpy()
    upper = np.triu(result, 1)
    return np.asarray(upper + upper.T)


def read_pairs(path: Path = PAIR_LIST) -> list[tuple[str, str]]:
    """The pairs of image names found by eye.

    Raises:
        DatasetError: If the list is missing or a line does not name two different images.
    """
    if not path.is_file():
        raise DatasetError(f"{path} is missing")
    pairs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        names = line.split()
        if len(names) != 2 or names[0] == names[1]:
            raise DatasetError(f"{path}: {line!r} does not name two different images")
        pairs.append((names[0], names[1]))
    return pairs


def find_overlaps(
    images: Sequence[Image], device: torch.device | None = None
) -> npt.NDArray[np.bool_]:
    """Which pairs of images show a common place, also if one of them is turned."""
    overlaps = np.zeros((len(images), len(images)), dtype=np.bool_)
    for turns in range(4):
        overlaps |= similarities(images, device, turns) >= GRAIN_THRESHOLD
    return overlaps


def overlap_groups(overlaps: npt.NDArray[np.bool_]) -> list[list[int]]:
    """Groups of image indices joined by overlaps, directly or through other images."""
    parent = list(range(len(overlaps)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for a, b in np.argwhere(np.triu(overlaps, 1)):
        parent[find(int(b))] = find(int(a))
    groups: dict[int, list[int]] = {}
    for index in range(len(parent)):
        groups.setdefault(find(index), []).append(index)
    return list(groups.values())


def assign_groups(
    groups: Sequence[Sequence[int]],
    labels: Sequence[int],
    rng: np.random.Generator,
    attempts: int = 10_000,
) -> dict[Split, list[int]]:
    """Give each group to one split.

    Groups are drawn in random order. The test split and then the validation split take every group
    that still fits, up to :data:`HELD_OUT` images per class, and the training split gets the rest.
    An order that does not fill both exactly is drawn again.

    Args:
        groups: Image indices, each index in one group.
        labels: The class of each image. A group can hold images of several classes.
        rng: Source of the order.
        attempts: Orders to try.

    Raises:
        ValueError: If no order fills the held-out splits.
    """
    classes = max(labels) + 1
    counts = [np.bincount([labels[i] for i in group], minlength=classes) for group in groups]
    for _ in range(attempts):
        result: dict[Split, list[int]] = {split: [] for split in SPLITS}
        free: dict[Split, npt.NDArray[np.int64]] = {
            split: np.full(classes, HELD_OUT) for split in ("test", "val")
        }
        for index in rng.permutation(len(groups)):
            target: Split = "train"
            if len(groups[index]) <= MAX_HELD_OUT_GROUP:
                target = next((s for s in free if np.all(counts[index] <= free[s])), "train")
            if target != "train":
                free[target] -= counts[index]
            result[target] += groups[index]
        if not any(f.any() for f in free.values()):
            return result
    raise ValueError(
        f"the groups do not fill validation and test with {HELD_OUT} images of each class"
    )


@dataclass(frozen=True, slots=True)
class GroupedSplit:
    """A split that keeps overlapping images together, with the figures that describe it."""

    names: Mapping[Split, list[str]]
    # The names of the images in each group of at least two.
    groups: list[list[str]]
    # One row per class and one for all images. A group with two classes counts in both rows.
    rows: list[dict[str, Any]]


def split_without_overlap(
    upstream: Mapping[Split, Sequence[Sample]],
    pairs: Sequence[tuple[str, str]] = (),
    seed: int = 0,
    device: torch.device | None = None,
) -> GroupedSplit:
    """Split all images again, with every overlap group in one split.

    Images of different classes are compared as well, because the crops of one photo can have
    different labels.

    Args:
        upstream: The split of the dataset release. It provides the images, and the result counts
            how many of its test images overlap with its training or validation images.
        pairs: Names of images that overlap although the comparison misses it.
        seed: Seed of the assignment and of the order in the lists.
        device: Where to compare the images; the CPU if unset.

    Raises:
        DatasetError: If a pair names an unknown image.
    """
    rng = np.random.default_rng(seed)
    # Sorted, so the result does not depend on the order of the release's lists.
    members = sorted(
        ((sample, split) for split in SPLITS for sample in upstream[split]),
        key=lambda member: member[0].path.stem,
    )
    names = [sample.path.stem for sample, _ in members]
    labels = [sample.label for sample, _ in members]
    positions = {name: i for i, name in enumerate(names)}
    unknown = sorted({name for pair in pairs for name in pair} - set(positions))
    if unknown:
        raise DatasetError(f"the pairs name unknown images: {', '.join(unknown)}")
    overlaps = find_overlaps([read_gray(sample.path) for sample, _ in members], device)
    for first, second in pairs:
        a, b = positions[first], positions[second]
        overlaps[a, b] = overlaps[b, a] = True
    groups = overlap_groups(overlaps)
    assigned = assign_groups(groups, labels, rng)

    in_test = np.array([split == "test" for _, split in members])
    leaking = in_test & overlaps[:, ~in_test].any(axis=1)
    owner = {i: split for split in SPLITS for i in assigned[split]}
    rows = []
    for name, chosen in (
        *((cls, {i for i, x in enumerate(labels) if x == k}) for k, cls in enumerate(CLASSES)),
        ("total", set(range(len(members)))),
    ):
        own = [group for group in groups if chosen & set(group)]
        inside = np.array([i in chosen for i in range(len(members))])
        rows.append(
            {
                "class": name,
                "images": len(chosen),
                "groups": len(own),
                "largest_group": max(len(group) for group in own),
                "images_in_large_groups": sum(
                    len(chosen & set(group)) for group in own if len(group) > MAX_HELD_OUT_GROUP
                ),
                "val_groups": sum(owner[group[0]] == "val" for group in own),
                "test_groups": sum(owner[group[0]] == "test" for group in own),
                "release_test_images": int((in_test & inside).sum()),
                "release_test_overlapping": int((leaking & inside).sum()),
            }
        )
    # Shuffled, so the first images of a class do not all come from one strip.
    lists = {s: [names[i] for i in rng.permutation(assigned[s])] for s in SPLITS}
    joined = [[names[i] for i in group] for group in groups if len(group) > 1]
    return GroupedSplit(lists, joined, rows)


def split_to_markdown(data: Mapping[str, Any]) -> str:
    """The table of ``results/split.json``."""
    columns = (
        "images",
        "groups",
        "largest_group",
        "images_in_large_groups",
        "val_groups",
        "test_groups",
        "release_test_overlapping",
    )
    lines = [
        f"| Class | Images | Groups | Largest group | Images in groups above {MAX_HELD_OUT_GROUP} "
        "| Groups in val | Groups in test | Release: test images that overlap train or val |",
        "| --- |" + " ---: |" * len(columns),
        *(
            f"| {row['class']} | " + " | ".join(str(row[c]) for c in columns) + " |"
            for row in data["split"]
        ),
    ]
    return "\n".join(lines) + "\n\n" + str(data["note"])
