"""COCO average precision of a detector as plain data, and its Markdown rendering."""

import contextlib
import io
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from sdi.dataset import Boxes
from sdi.detector import DETECTION_SIZE, Detections


@dataclass(frozen=True, slots=True)
class DetectionReport:
    """Average precision over all classes and per class.

    ``ap`` is the COCO metric, the mean over the IoU thresholds from 0.5 to 0.95. ``ap50`` and
    ``ap75`` use a single threshold.
    """

    ap: float
    ap50: float
    ap75: float
    class_ap: dict[str, float]
    class_ap50: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        """The report as JSON-ready data, rounded to four decimals."""
        data = asdict(self)
        return {
            k: {c: round(x, 4) for c, x in v.items()} if isinstance(v, dict) else round(v, 4)
            for k, v in data.items()
        }


def _xywh(corners: Any) -> list[float]:
    x1, y1, x2, y2 = (float(v) for v in corners)
    return [x1, y1, x2 - x1, y2 - y1]


def average_precision(
    truth: Sequence[Boxes], found: Sequence[Detections], classes: Sequence[str]
) -> DetectionReport:
    """COCO average precision with at most 100 detections per image.

    Raises:
        ValueError: If the sequences differ in length or a class has no box in ``truth``.
    """
    if len(truth) != len(found):
        raise ValueError(f"{len(truth)} images with boxes but {len(found)} with detections")
    present = {int(c) for boxes in truth for c in boxes.labels}
    if present != set(range(len(classes))):
        raise ValueError("every class needs at least one box")
    annotations: list[dict[str, Any]] = []
    for image, boxes in enumerate(truth):
        for label, corners in zip(boxes.labels, boxes.corners * DETECTION_SIZE, strict=True):
            box = _xywh(corners)
            annotations.append(
                {
                    "id": len(annotations) + 1,
                    "image_id": image,
                    "category_id": int(label),
                    "bbox": box,
                    "area": box[2] * box[3],
                    "iscrowd": 0,
                }
            )
    results = [
        {"image_id": i, "category_id": int(c), "bbox": _xywh(b), "score": float(s)}
        for i, d in enumerate(found)
        for b, s, c in zip(d.corners, d.scores, d.labels, strict=True)
    ]
    if not results:
        nothing = dict.fromkeys(classes, 0.0)
        return DetectionReport(0.0, 0.0, 0.0, nothing, dict(nothing))
    # pycocotools prints its progress.
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO()
        coco.dataset = {
            "info": {},
            "images": [{"id": i} for i in range(len(truth))],
            "annotations": annotations,
            "categories": [{"id": i, "name": c} for i, c in enumerate(classes)],
        }
        coco.createIndex()
        evaluation = COCOeval(coco, coco.loadRes(results), "bbox")
        evaluation.evaluate()
        evaluation.accumulate()
    # IoU thresholds x recall steps x classes x area ranges x detection limits.
    precision = evaluation.eval["precision"][:, :, :, 0, -1]
    per_class = precision.mean(axis=1)
    return DetectionReport(
        ap=float(per_class.mean()),
        ap50=float(per_class[0].mean()),
        ap75=float(per_class[5].mean()),
        class_ap={c: float(per_class[:, i].mean()) for i, c in enumerate(classes)},
        class_ap50={c: float(per_class[0, i]) for i, c in enumerate(classes)},
    )


def _spread(values: Sequence[float]) -> str:
    if len(values) == 1:
        return f"{values[0]:.3f}"
    return f"{np.mean(values):.3f} ± {np.std(values, ddof=1):.3f}"


def detection_to_markdown(data: dict[str, Any]) -> str:
    """The Markdown of ``results/detection.json``, with mean and spread over the seeds."""
    runs = data["detection"]
    seeds = ", ".join(str(r["seed"]) for r in runs)
    lines = [
        f"**{data['model']}** on the {data['split']} split, {data['images']} images with "
        f"{data['boxes']} boxes, seeds {seeds}",
        "",
        "| Class | Boxes | AP50 | AP50-95 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, count in data["class_boxes"].items():
        ap50 = _spread([r["class_ap50"][name] for r in runs])
        lines.append(
            f"| {name} | {count} | {ap50} | {_spread([r['class_ap'][name] for r in runs])} |"
        )
    ap50, ap = _spread([r["ap50"] for r in runs]), _spread([r["ap"] for r in runs])
    lines.append(f"| **all** | {data['boxes']} | **{ap50}** | **{ap}** |")
    return "\n".join(lines) + f"\n\n{data['note']}"


def detection_benchmark_to_markdown(rows: Sequence[dict[str, Any]], note: str) -> str:
    """A Markdown table of the rows in ``results/detection_benchmark.json``."""
    lines = [
        "| Runtime | Device | AP50 | AP50-95 | Model size | Median latency | p95 latency |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    lines += [
        f"| {r['runtime']} | {r['device']} | {r['ap50']:.3f} | {r['ap']:.3f} "
        f"| {r['size_mb']:.1f} MB | {r['median_ms']:.2f} ms | {r['p95_ms']:.2f} ms |"
        for r in rows
    ]
    return "\n".join(lines) + f"\n\n{note}"
