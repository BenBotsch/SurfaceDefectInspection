"""Train the detector and keep the epoch with the best validation AP."""

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import FCOS

from sdi.dataset import CLASSES, Boxes, Sample, load_boxes
from sdi.detection_metrics import average_precision
from sdi.detector import (
    DETECTION_SIZE,
    RawDetector,
    build_detector,
    detect,
    losses,
    to_detection_tensor,
)
from sdi.preprocess import Image, read_gray
from sdi.train import seed_everything

Item = tuple[torch.Tensor, dict[str, torch.Tensor]]


@dataclass(frozen=True, slots=True)
class DetectionConfig:
    """Hyperparameters; the defaults produced the results in the README."""

    epochs: int = 30
    batch_size: int = 16
    learning_rate: float = 2e-4
    weight_decay: float = 1e-4
    warmup_steps: int = 200
    seed: int = 0
    pretrained: bool = True


def augment_boxes(image: Image, boxes: Boxes, rng: np.random.Generator) -> tuple[Image, Boxes]:
    """Random flips of image and boxes and a mild brightness and contrast change."""
    corners = boxes.corners.copy()
    for axis in (0, 1):  # 0 mirrors x, 1 mirrors y
        if rng.random() < 0.5:
            image = np.asarray(cv2.flip(image, 1 - axis), dtype=np.uint8)
            corners[:, [axis, axis + 2]] = 1 - corners[:, [axis + 2, axis]]
    alpha, beta = rng.uniform(0.85, 1.15), rng.uniform(-15, 15)
    # As in the training of the classifier. convertScaleAbs turns values below 0 positive instead of
    # clipping them, which concerns about 0.06 % of the training pixels.
    image = np.asarray(cv2.convertScaleAbs(image, alpha=alpha, beta=beta), dtype=np.uint8)
    return image, Boxes(boxes.labels, corners)


class BoxDataset(Dataset[Item]):
    """Augmented images with their boxes in the form torchvision's FCOS expects."""

    def __init__(self, samples: Sequence[Sample], rng: np.random.Generator) -> None:
        self._items = [(read_gray(s.path), load_boxes(s)) for s in samples]
        self._rng = rng

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, index: int) -> Item:
        image, boxes = augment_boxes(*self._items[index], self._rng)
        return torch.from_numpy(to_detection_tensor(image)), {
            "boxes": torch.from_numpy(boxes.corners * DETECTION_SIZE),
            "labels": torch.from_numpy(boxes.labels),
        }


def _collate(items: list[Item]) -> tuple[torch.Tensor, list[dict[str, torch.Tensor]]]:
    return torch.stack([i[0] for i in items]), [i[1] for i in items]


def train_detector(
    train_samples: Sequence[Sample],
    val_samples: Sequence[Sample],
    output: Path,
    config: DetectionConfig | None = None,
    log: Callable[[str], None] = print,
) -> Path:
    """Train, write ``model.pt``, ``history.json`` and ``config.json`` to ``output``.

    The saved weights are those of the epoch with the best AP50-95 on the validation split.

    Returns:
        The path of ``model.pt``.
    """
    config = config or DetectionConfig()
    seed_everything(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_detector(len(CLASSES), pretrained=config.pretrained).to(device)
    loader = DataLoader(
        BoxDataset(train_samples, np.random.default_rng(config.seed)),
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=_collate,
        generator=torch.Generator().manual_seed(config.seed),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    steps = config.epochs * len(loader)
    warmup = min(config.warmup_steps, steps // 2)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: (
            (step + 1) / (warmup + 1)
            if step < warmup
            else (1 + np.cos(np.pi * (step - warmup) / max(1, steps - warmup))) / 2
        ),
    )
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    val_images = [read_gray(s.path) for s in val_samples]
    truth = [load_boxes(s) for s in val_samples]
    output.mkdir(parents=True, exist_ok=True)
    path = output / "model.pt"
    best, history = -1.0, []
    for epoch in range(1, config.epochs + 1):
        model.train()
        start, total = time.perf_counter(), 0.0
        for images, targets in loader:
            moved = [{k: v.to(device) for k, v in t.items()} for t in targets]
            optimizer.zero_grad()
            with torch.autocast(device.type, enabled=scaler.is_enabled()):
                loss = torch.stack(list(losses(model, images.to(device), moved).values())).sum()
            scaler.scale(loss).backward()  # type: ignore[no-untyped-call]
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            total += loss.item() * len(images)
        # RawDetector shares its modules with the model, so this evaluates the current weights.
        found = detect(RawDetector(model).to(device), val_images, device)
        result = average_precision(truth, found, CLASSES)
        mean_loss = total / len(train_samples)
        history.append(
            {"epoch": epoch, "loss": mean_loss, "val_ap": result.ap, "val_ap50": result.ap50}
        )
        log(
            f"epoch {epoch:2d}: loss {mean_loss:.4f}, val AP {result.ap:.4f}, AP50 "
            f"{result.ap50:.4f} ({time.perf_counter() - start:.0f}s)"
        )
        if result.ap > best:
            best = result.ap
            torch.save(model.state_dict(), path)
    (output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (output / "config.json").write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")
    return path


def load_detector(path: Path, device: torch.device | None = None) -> FCOS:
    """A trained detector from ``model.pt``."""
    model = build_detector(len(CLASSES), pretrained=False)
    model.load_state_dict(torch.load(path, map_location=device or "cpu", weights_only=True))
    return model.to(device or torch.device("cpu")).eval()
