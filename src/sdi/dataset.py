"""NEU-DET steel surface images: download at a pinned revision, splits and labels.

The images come from the NEU Surface Defect Database (Song and Yan, 2013) in the cleaned release
``KeenForgeAI/NEU-DET-corrected``, which removes duplicates. The release also has a split, but it
puts overlapping crops of one strip into different splits. This package has its own lists in
``splits/``, written by ``sdi split`` with overlapping images kept together. The upstream data has
no stated licence, so this repository does not ship it; :func:`download` fetches it and checks
every file against the checksum the Hub lists for it: the SHA-256 for LFS files, the Git blob hash
for the others.
"""

import hashlib
import os
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import httpx
import numpy as np
import numpy.typing as npt

REPOSITORY = "KeenForgeAI/NEU-DET-corrected"
REVISION = "cbb799e5e5b8198d6228d94778f835082e42883c"
CLASSES = (
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
)
# The versioned lists of this package, one image name per line.
SPLIT_LISTS = Path(__file__).parent / "splits"

Split = Literal["train", "val", "test"]
SPLITS: tuple[Split, ...] = ("train", "val", "test")


class DatasetError(Exception):
    """The dataset is missing, incomplete or does not match its checksums."""


@dataclass(frozen=True, slots=True)
class Sample:
    """One image with its class index into :data:`CLASSES`."""

    path: Path
    label: int


@dataclass(frozen=True, slots=True)
class Boxes:
    """The defects of one image: N class indices and an N x 4 array of corners.

    Corners are ``x1, y1, x2, y2`` as a share of the image width and height.
    """

    labels: npt.NDArray[np.int64]
    corners: npt.NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class RemoteFile:
    """A file of the dataset repository with its expected checksum.

    ``sha256`` is set for LFS files, ``blob_oid`` (the Git blob SHA-1) for every file.
    """

    path: str
    sha256: str | None
    blob_oid: str | None


def label_of(name: str) -> int:
    """The class index of an image name such as ``rolled-in_scale_12``.

    Raises:
        DatasetError: If the name starts with no known class.
    """
    for index, cls in enumerate(CLASSES):
        number = name[len(cls) + 1 :].split(".", maxsplit=1)[0]
        if name.startswith(f"{cls}_") and number.isdigit():
            return index
    raise DatasetError(f"no class in image name {name!r}")


def load_split(root: Path, split: Split, lists: Path = SPLIT_LISTS) -> list[Sample]:
    """The samples of one split, in the order of its list file.

    The images stay in the folders of the release, whose names follow the split of the release.

    Raises:
        DatasetError: If the list file or an image is missing, or the list is empty or names an
            image twice.
    """
    listing = lists / f"{split}.txt"
    if not listing.is_file():
        raise DatasetError(f"{listing} is missing; run `sdi split` first")
    names = listing.read_text(encoding="utf-8").split()
    if not names or len(names) != len(set(names)):
        raise DatasetError(f"{listing} is empty or names an image twice; run `sdi split` again")
    return [_sample(root, name, SPLITS) for name in names]


def load_release_split(root: Path, split: Split) -> list[Sample]:
    """The samples of one split of the dataset release, which separates overlapping images.

    Raises:
        DatasetError: If the list file or an image is missing.
    """
    listing = root / "ImageSets" / f"{split}.txt"
    if not listing.is_file():
        raise DatasetError(f"{listing} is missing; run `sdi download` first")
    return [_sample(root, name, (split,)) for name in listing.read_text(encoding="utf-8").split()]


def load_boxes(sample: Sample) -> Boxes:
    """The bounding boxes of an image, from the YOLO label file of the release.

    Raises:
        DatasetError: If the label file is missing, empty or malformed.
    """
    images = sample.path.parent
    path = images.parents[1] / "labels" / images.name / f"{sample.path.stem}.txt"
    if not path.is_file():
        raise DatasetError(f"{path} is missing; run `sdi download`")
    try:
        rows = np.array(
            [[float(v) for v in line.split()] for line in path.read_text("utf-8").splitlines()]
        ).reshape(-1, 5)
    except ValueError as error:
        raise DatasetError(f"{path} is not a YOLO label file") from error
    labels, centre, size = rows[:, 0].astype(np.int64), rows[:, 1:3], rows[:, 3:]
    if len(rows) == 0 or labels.min() < 0 or labels.max() >= len(CLASSES) or size.min() <= 0:
        raise DatasetError(f"{path} has no boxes, an unknown class or an empty box")
    corners = np.concatenate([centre - size / 2, centre + size / 2], axis=1)
    return Boxes(labels, np.clip(corners, 0, 1).astype(np.float32))


def _sample(root: Path, name: str, folders: Sequence[str]) -> Sample:
    for folder in folders:
        path = root / "images" / folder / f"{name}.jpg"
        if path.is_file():
            return Sample(path, label_of(name))
    raise DatasetError(f"{name}.jpg is missing in {root / 'images'}; run `sdi download`")


def remote_files(client: httpx.Client) -> Iterator[RemoteFile]:
    """The images, box labels and split lists of the pinned revision, following the API's pages."""
    base = f"https://huggingface.co/api/datasets/{REPOSITORY}/tree/{REVISION}"
    folders = [f"{kind}/{split}" for kind in ("images", "labels") for split in SPLITS]
    for folder in ("ImageSets", *folders):
        url: str | None = f"{base}/{folder}"
        while url is not None:
            response = client.get(url)
            response.raise_for_status()
            for entry in response.json():
                if entry["type"] == "file":
                    yield RemoteFile(
                        entry["path"], entry.get("lfs", {}).get("oid"), entry.get("oid")
                    )
            url = response.links.get("next", {}).get("url")


def download(
    root: Path,
    client: httpx.Client | None = None,
    progress: Callable[[int], None] = lambda _: None,
) -> int:
    """Download what is missing or changed into ``root`` and check every file.

    Every file is verified against the checksum listed by the Hub, and written atomically, so an
    interrupted download never leaves a partial file that later counts as complete.

    Args:
        root: Target directory.
        client: HTTP client; a new one if unset.
        progress: Called with the number of files checked so far.

    Returns:
        The number of files downloaded.

    Raises:
        DatasetError: If a file has no checksum, does not match it, or lies outside ``root``.
    """
    own = client is None
    client = client or httpx.Client(timeout=60, follow_redirects=True)
    fetched = 0
    try:
        for count, remote in enumerate(remote_files(client), start=1):
            target = _target(root, remote.path)
            if not (target.is_file() and _matches(target.read_bytes(), remote)):
                url = (
                    f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/{remote.path}"
                )
                response = client.get(url)
                response.raise_for_status()
                if not _matches(response.content, remote):
                    kind = "SHA-256" if remote.sha256 else "Git blob hash"
                    raise DatasetError(f"{remote.path} does not match its {kind}")
                _write_atomic(target, response.content)
                fetched += 1
            progress(count)
    finally:
        if own:
            client.close()
    return fetched


def _target(root: Path, name: str) -> Path:
    target = (root / name).resolve()
    if not target.is_relative_to(root.resolve()):
        raise DatasetError(f"{name!r} lies outside {root}")
    return target


def _matches(content: bytes, remote: RemoteFile) -> bool:
    if remote.sha256:
        return hashlib.sha256(content).hexdigest() == remote.sha256
    if remote.blob_oid:
        blob = hashlib.sha1(b"blob %d\0" % len(content) + content, usedforsecurity=False)
        return blob.hexdigest() == remote.blob_oid
    raise DatasetError(f"{remote.path} has no checksum on the Hub")


def _write_atomic(target: Path, content: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f"{target.name}.part")
    partial.write_bytes(content)
    os.replace(partial, target)
