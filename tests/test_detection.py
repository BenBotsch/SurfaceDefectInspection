import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from sdi.dataset import CLASSES, Boxes, DatasetError, Sample, load_boxes
from sdi.detection_metrics import average_precision, detection_to_markdown
from sdi.detection_runtimes import (
    OnnxDetector,
    TensorRtDetector,
    build_engine,
    export_detector,
)
from sdi.detection_train import DetectionConfig, augment_boxes, load_detector, train_detector
from sdi.detector import (
    DETECTION_SIZE,
    LIMIT,
    Detections,
    RawDetector,
    build_detector,
    select,
    to_detection_tensor,
)
from sdi.preprocess import Image


def striped_image(seed: int = 0) -> Image:
    rng = np.random.default_rng(seed)
    return np.asarray(rng.integers(0, 256, (200, 200)), dtype=np.uint8)


def write_sample(root: Path, name: str, label: int, line: str) -> Sample:
    for kind in ("images", "labels"):
        (root / kind / "train").mkdir(parents=True, exist_ok=True)
    path = root / "images" / "train" / f"{name}.jpg"
    cv2.imwrite(str(path), striped_image(label))
    (root / "labels" / "train" / f"{name}.txt").write_text(line)
    return Sample(path, label)


def test_boxes_are_corners_with_the_class_of_each_line(tmp_path: Path) -> None:
    sample = write_sample(tmp_path, "scratches_1", 5, "5 0.5 0.5 0.2 0.4\n1 0.05 0.9 0.2 0.2\n")

    boxes = load_boxes(sample)

    assert boxes.labels.tolist() == [5, 1]
    np.testing.assert_allclose(boxes.corners, [[0.4, 0.3, 0.6, 0.7], [0, 0.8, 0.15, 1]], atol=1e-6)


@pytest.mark.parametrize("line", ["", "6 0.5 0.5 0.2 0.2", "1 0.5 0.5 0 0.2", "1 0.5", "x 1 1 1 1"])
def test_malformed_labels_are_an_error(tmp_path: Path, line: str) -> None:
    with pytest.raises(DatasetError):
        load_boxes(write_sample(tmp_path, "inclusion_1", 1, line))


def test_missing_labels_say_to_download(tmp_path: Path) -> None:
    sample = write_sample(tmp_path, "inclusion_1", 1, "1 0.5 0.5 0.2 0.2")
    (tmp_path / "labels" / "train" / "inclusion_1.txt").unlink()

    with pytest.raises(DatasetError, match="sdi download"):
        load_boxes(sample)


def test_flips_move_the_boxes_with_the_image() -> None:
    image = np.zeros((200, 200), dtype=np.uint8)
    image[20:60, 10:100] = 200
    boxes = Boxes(np.array([1]), np.array([[0.05, 0.1, 0.5, 0.3]], dtype=np.float32))
    seen = set()
    for seed in range(20):
        flipped, moved = augment_boxes(image, boxes, np.random.default_rng(seed))
        rows, columns = np.nonzero(flipped > 100)
        extent = [columns.min(), rows.min(), columns.max() + 1, rows.max() + 1]
        np.testing.assert_allclose(moved.corners[0] * 200, extent, atol=1e-3)
        seen.add(tuple(extent))
    assert len(seen) == 4


def test_suppression_is_per_class_and_keeps_the_best_score() -> None:
    corners = np.array([[0, 0, 10, 10], [0, 0, 10, 9], [50, 50, 60, 60]], dtype=np.float32)
    scores = np.array([[0.6, 0.0], [0.9, 0.5], [0.04, 0.3]], dtype=np.float32)

    found = select(scores, corners)

    assert found.labels.tolist() == [0, 1, 1]
    np.testing.assert_allclose(found.scores, [0.9, 0.5, 0.3])
    np.testing.assert_allclose(found.corners[0], corners[1])


def test_nothing_above_the_threshold_gives_no_detections() -> None:
    found = select(np.zeros((4, 6), np.float32), np.zeros((4, 4), np.float32))

    assert found.corners.shape == (0, 4)
    assert len(found.scores) == len(found.labels) == 0


def test_detections_are_limited_per_image() -> None:
    x = np.arange(150, dtype=np.float32) * 20
    corners = np.stack([x, x * 0, x + 10, x * 0 + 10], axis=1)

    assert len(select(np.full((150, 1), 0.5, np.float32), corners).scores) == LIMIT


def test_decoding_matches_torchvision() -> None:
    torch.manual_seed(0)
    model = build_detector(2, pretrained=False).eval()
    model.score_thresh = 0.05
    # An untrained head scores about 0.07 everywhere, so shift some cells above the threshold.
    torch.nn.init.normal_(model.head.classification_head.cls_logits.weight, std=2.0)
    torch.nn.init.normal_(model.head.regression_head.bbox_reg.weight, std=0.5)
    tensor = torch.from_numpy(to_detection_tensor(striped_image()))
    with torch.inference_mode():
        expected = model([tensor])[0]
        scores, corners = RawDetector(model)(tensor[None])
    found = select(scores[0].numpy(), corners[0].numpy())

    assert len(expected["scores"]) > 10
    np.testing.assert_allclose(found.scores[:10], expected["scores"][:10], atol=1e-5)
    np.testing.assert_allclose(found.corners[:10], expected["boxes"][:10], atol=1e-3)


def one_box_per_class() -> list[Boxes]:
    corners = np.array([[0.25, 0.25, 0.75, 0.75]], dtype=np.float32)
    return [Boxes(np.array([c]), corners) for c in range(len(CLASSES))]


def as_detections(boxes: Boxes, shift: float = 0.0) -> Detections:
    corners = (boxes.corners * DETECTION_SIZE + shift).astype(np.float32)
    return Detections(corners, np.full(len(corners), 0.9, np.float32), boxes.labels)


def test_perfect_detections_have_an_average_precision_of_one() -> None:
    truth = one_box_per_class()

    report = average_precision(truth, [as_detections(b) for b in truth], CLASSES)

    assert report.ap == report.ap50 == report.ap75 == pytest.approx(1)


def test_a_missed_class_and_a_shifted_box_cost_precision() -> None:
    truth = one_box_per_class()
    found = [as_detections(b) for b in truth]
    found[0] = as_detections(Boxes(np.array([1]), truth[0].corners))
    # A shift of 16 of 128 pixels on both axes leaves an IoU of 0.62.
    found[5] = as_detections(truth[5], shift=16)

    report = average_precision(truth, found, CLASSES)

    assert report.class_ap50["crazing"] == 0
    assert report.class_ap50["scratches"] == pytest.approx(1)
    assert report.class_ap["scratches"] == pytest.approx(0.3)
    assert report.ap75 == pytest.approx(3.5 / 6, abs=0.01)


def test_no_detections_have_an_average_precision_of_zero() -> None:
    nothing = select(np.zeros((1, 6), np.float32), np.zeros((1, 4), np.float32))

    assert average_precision(one_box_per_class(), [nothing] * 6, CLASSES).ap == 0


def test_a_class_without_boxes_is_an_error() -> None:
    truth = one_box_per_class()[:5]

    with pytest.raises(ValueError, match="every class"):
        average_precision(truth, [as_detections(b) for b in truth], CLASSES)


@pytest.fixture(scope="module")
def onnx_model(tmp_path_factory: pytest.TempPathFactory) -> Path:
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("detector") / "model.onnx"
    return export_detector(build_detector(len(CLASSES), pretrained=False), path)


def test_onnx_runtime_matches_pytorch(onnx_model: Path) -> None:
    torch.manual_seed(0)
    model = RawDetector(build_detector(len(CLASSES), pretrained=False).eval())
    tensor = to_detection_tensor(striped_image())
    with torch.inference_mode():
        expected = [o[0].numpy() for o in model(torch.from_numpy(tensor)[None])]

    scores, corners = OnnxDetector(onnx_model)(tensor)

    np.testing.assert_allclose(scores, expected[0], atol=1e-5)
    np.testing.assert_allclose(corners, expected[1], atol=1e-3)


def test_half_precision_export_stays_close_to_full_precision(
    onnx_model: Path, tmp_path: Path
) -> None:
    torch.manual_seed(0)
    model = build_detector(len(CLASSES), pretrained=False)
    half = export_detector(model, tmp_path / "half.onnx", half=True)
    tensor = to_detection_tensor(striped_image())
    expected = OnnxDetector(onnx_model)(tensor)

    scores, corners = OnnxDetector(half)(tensor)

    assert half.stat().st_size < 0.6 * onnx_model.stat().st_size
    assert scores.dtype == corners.dtype == np.float32
    np.testing.assert_allclose(scores, expected[0], atol=1e-2)
    np.testing.assert_allclose(corners, expected[1], atol=0.1)  # pixels of 256


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")
def test_tensorrt_matches_onnx_runtime(onnx_model: Path, tmp_path: Path) -> None:
    pytest.importorskip("tensorrt")
    tensor = to_detection_tensor(striped_image())
    expected = OnnxDetector(onnx_model)(tensor)

    scores, corners = TensorRtDetector(build_engine(onnx_model, tmp_path / "model.engine"))(tensor)

    np.testing.assert_allclose(scores, expected[0], atol=1e-4)
    np.testing.assert_allclose(corners, expected[1], atol=1e-2)


def test_training_writes_a_model_that_loads(tmp_path: Path) -> None:
    samples = [
        write_sample(tmp_path, f"{name}_1", i, f"{i} 0.5 0.5 0.4 0.4")
        for i, name in enumerate(CLASSES)
    ]
    config = DetectionConfig(epochs=1, batch_size=3, pretrained=False)

    path = train_detector(samples, samples, tmp_path / "run", config, log=lambda _: None)

    assert not load_detector(path).training
    history = json.loads((tmp_path / "run" / "history.json").read_text())
    assert history[0]["epoch"] == 1
    assert np.isfinite(history[0]["loss"])


def test_markdown_shows_mean_and_spread_over_the_seeds() -> None:
    run = {"class_ap": {"crazing": 0.2}, "class_ap50": {"crazing": 0.5}}
    data = {
        "model": "FCOS",
        "split": "test",
        "images": 2,
        "boxes": 3,
        "class_boxes": {"crazing": 3},
        "note": "A note.",
        "detection": [
            {"seed": 0, "ap": 0.2, "ap50": 0.5, **run},
            {"seed": 1, "ap": 0.4, "ap50": 0.7, **run},
        ],
    }

    markdown = detection_to_markdown(data)

    assert "| crazing | 3 | 0.500 ± 0.000 | 0.200 ± 0.000 |" in markdown
    assert "**0.600 ± 0.141** | **0.300 ± 0.141**" in markdown
