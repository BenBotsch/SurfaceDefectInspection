"""FCOS with a ResNet18 backbone for single-channel images, and its post-processing.

:class:`RawDetector` is the part that every runtime executes: a tensor in, scores and boxes for each
of the feature map cells out. Thresholding and non-maximum suppression follow in NumPy with
:func:`select`, so PyTorch, ONNX Runtime and TensorRT share them.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

import cv2
import numpy as np
import numpy.typing as npt
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.models.detection import FCOS
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.backbone_utils import _resnet_fpn_extractor
from torchvision.ops.feature_pyramid_network import LastLevelP6P7

from sdi.preprocess import MEAN, STD, Image, Tensor

STRIDES = (8, 16, 32, 64, 128)
# Side of the input in pixels. A multiple of the largest stride, so that cells do not overlap.
DETECTION_SIZE = 256

# Boxes that enter and leave non-maximum suppression at most, per image.
CANDIDATES = 1000
LIMIT = 100

FloatArray = npt.NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class Detections:
    """Detections of one image, best score first. Corners are in input pixels."""

    corners: FloatArray
    scores: FloatArray
    labels: npt.NDArray[np.int64]


def build_detector(num_classes: int, *, pretrained: bool = True) -> FCOS:
    """FCOS on a ResNet18 feature pyramid with a one-channel stem.

    With ``pretrained``, the backbone starts from ImageNet weights, summed over the colour
    channels in the first convolution as in :func:`sdi.model.build_model`.
    """
    body = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    rgb = body.conv1.weight.detach()
    body.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    if pretrained:
        with torch.no_grad():
            body.conv1.weight.copy_(rgb.sum(dim=1, keepdim=True))
    backbone = _resnet_fpn_extractor(
        body, trainable_layers=5, returned_layers=[2, 3, 4], extra_blocks=LastLevelP6P7(256, 256)
    )
    return FCOS(
        backbone,
        num_classes,
        min_size=DETECTION_SIZE,
        max_size=DETECTION_SIZE,
        # The input is normalised by to_detection_tensor already.
        image_mean=[0.0],
        image_std=[1.0],
        anchor_generator=AnchorGenerator(tuple((s,) for s in STRIDES), ((1.0,),) * len(STRIDES)),
    )


def to_detection_tensor(gray: Image) -> Tensor:
    """Resize bilinearly to the detector input and normalise to a 1 x H x W float tensor."""
    size = (DETECTION_SIZE, DETECTION_SIZE)
    resized = cv2.resize(gray, size, interpolation=cv2.INTER_LINEAR).astype(np.float32)
    normalised = (resized / np.float32(255) - np.float32(MEAN)) / np.float32(STD)
    return np.asarray(normalised, dtype=np.float32)[np.newaxis]


def _cells() -> tuple[torch.Tensor, torch.Tensor]:
    """Centre and stride of every feature map cell, in the order of the FCOS head."""
    centres, strides = [], []
    for stride in STRIDES:
        axis = torch.arange(DETECTION_SIZE // stride, dtype=torch.float32) * stride
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        centres.append(torch.stack([x.flatten(), y.flatten()], dim=1))
        strides.append(torch.full((len(axis) ** 2, 1), float(stride)))
    return torch.cat(centres), torch.cat(strides)


class RawDetector(nn.Module):
    """The network with decoded boxes but without thresholds, for inference and export.

    With ``half``, the network computes in FP16. Input and outputs stay FP32 and so does the box
    decoding, because FP16 resolves a coordinate near 256 only to an eighth of a pixel.
    """

    centres: torch.Tensor
    strides: torch.Tensor

    def __init__(self, model: FCOS, *, half: bool = False) -> None:
        super().__init__()
        self.dtype = torch.float16 if half else torch.float32
        self.backbone = model.backbone.to(self.dtype)
        self.head = model.head.to(self.dtype)
        centres, strides = _cells()
        self.register_buffer("centres", centres)
        self.register_buffer("strides", strides)

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Scores (batch, cells, classes) and corners in input pixels (batch, cells, 4)."""
        out = self.head(list(self.backbone(image.to(self.dtype)).values()))
        logits, centreness = out["cls_logits"].float(), out["bbox_ctrness"].float()
        scores = torch.sqrt(torch.sigmoid(logits) * torch.sigmoid(centreness))
        distances = out["bbox_regression"].float() * self.strides
        corners = torch.cat(
            [self.centres - distances[..., :2], self.centres + distances[..., 2:]], dim=-1
        )
        return scores, corners.clamp(0, DETECTION_SIZE)


def select(
    scores: FloatArray,
    corners: FloatArray,
    *,
    min_score: float = 0.05,
    max_overlap: float = 0.6,
) -> Detections:
    """Threshold the raw output of one image and suppress overlapping boxes of the same class."""
    cells, labels = np.nonzero(scores > min_score)
    found = scores[cells, labels]
    order = np.argsort(-found, kind="stable")[:CANDIDATES]
    boxes, found, labels = corners[cells[order]], found[order], labels[order]
    areas = np.prod(np.clip(boxes[:, 2:] - boxes[:, :2], 0, None), axis=1)
    alive = np.ones(len(boxes), dtype=bool)
    kept: list[int] = []
    for i in range(len(boxes)):
        if not alive[i]:
            continue
        kept.append(i)
        if len(kept) == LIMIT:
            break
        low = np.maximum(boxes[i, :2], boxes[:, :2])
        high = np.minimum(boxes[i, 2:], boxes[:, 2:])
        shared = np.prod(np.clip(high - low, 0, None), axis=1)
        iou = shared / np.maximum(areas[i] + areas - shared, 1e-9)
        alive &= (iou <= max_overlap) | (labels != labels[i])
    return Detections(boxes[kept], found[kept], labels[kept].astype(np.int64))


def detect(
    model: RawDetector, images: Sequence[Image], device: torch.device, batch_size: int = 16
) -> list[Detections]:
    """Detections of every image with PyTorch."""
    model.eval()
    found: list[Detections] = []
    with torch.inference_mode():
        for start in range(0, len(images), batch_size):
            batch = np.stack([to_detection_tensor(i) for i in images[start : start + batch_size]])
            scores, corners = model(torch.from_numpy(batch).to(device))
            pairs = zip(scores.cpu().numpy(), corners.cpu().numpy(), strict=True)
            found += [select(s, c) for s, c in pairs]
    return found


def losses(
    model: FCOS, images: torch.Tensor, targets: list[dict[str, torch.Tensor]]
) -> dict[str, torch.Tensor]:
    """The three FCOS training losses of one batch."""
    return cast(dict[str, torch.Tensor], cast(Any, model)(list(images), targets))
