"""Command line of the project. ``sdi --help`` lists the commands."""

import argparse
import json
import platform
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from sdi.baseline import HogSvm
from sdi.benchmark import Row, Timing, benchmark_to_markdown, time_call
from sdi.dataset import (
    CLASSES,
    SPLIT_LISTS,
    SPLITS,
    download,
    load_boxes,
    load_release_split,
    load_split,
)
from sdi.detection_metrics import (
    average_precision,
    detection_benchmark_to_markdown,
    detection_to_markdown,
)
from sdi.detection_runtimes import (
    OnnxDetector,
    RawOutput,
    RuntimeUnavailableError,
    TensorRtDetector,
    build_engine,
    export_detector,
)
from sdi.detection_train import DetectionConfig, load_detector, train_detector
from sdi.detector import RawDetector, detect, select, to_detection_tensor
from sdi.export import (
    OnnxClassifier,
    calibration_samples,
    export_onnx,
    parity_fixture,
    quantize_onnx,
)
from sdi.metrics import (
    Report,
    SeedSummary,
    evaluate,
    seeds_to_markdown,
    summarize_seeds,
    to_markdown,
)
from sdi.overlap import (
    GRAIN_THRESHOLD,
    MAX_HELD_OUT_GROUP,
    MIN_OVERLAP,
    PAIR_LIST,
    read_pairs,
    split_to_markdown,
    split_without_overlap,
)
from sdi.preprocess import Image, Tensor, read_gray, to_tensor
from sdi.robustness import evaluate_robustness, robustness_to_markdown
from sdi.train import TrainConfig, image_probabilities, load, probabilities, train

DATA = Path("data/neu-det")
RUNS = Path("runs")
DETECTOR = RUNS / "detector"
RESULTS = Path("results")
FIGURES = Path("docs/figures")
# Figures without their title per language for the portfolio, with their texts in figures.json.
PAGE = FIGURES / "page"


def write_text(path: Path, text: str) -> None:
    """Write UTF-8 text with LF line endings, so results are identical on every platform."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _write_json(name: str, data: object) -> None:
    write_text(RESULTS / f"{name}.json", json.dumps(data, indent=2) + "\n")


def _write(report: Report, name: str, extra: dict[str, object] | None = None) -> None:
    _write_json(name, report.to_dict() | (extra or {}))
    write_text(RESULTS / f"{name}.md", to_markdown(report) + "\n")
    print(to_markdown(report))


def _seeds_markdown(data: dict[str, Any]) -> str:
    s = data["summary"]
    summary = SeedSummary(tuple(s["seeds"]), tuple(s["accuracy"]), tuple(s["macro_f1"]))
    return seeds_to_markdown(data["model"], summary)


# The first key that a results file contains decides how it is rendered.
RENDERERS: dict[str, Callable[[dict[str, Any]], str]] = {
    "confusion": lambda d: to_markdown(Report.from_dict(d)),
    "summary": _seeds_markdown,
    "benchmark": lambda d: benchmark_to_markdown(d["benchmark"], d["note"]),
    "detection": detection_to_markdown,
    "detection_benchmark": lambda d: detection_benchmark_to_markdown(
        d["detection_benchmark"], d["note"]
    ),
    "robustness": robustness_to_markdown,
    "split": split_to_markdown,
}


def render(data: dict[str, Any]) -> str | None:
    """The Markdown of a results JSON file, or None for files without one."""
    for key, renderer in RENDERERS.items():
        if key in data:
            return renderer(data)
    return None


def report(check: bool) -> int:
    """Render ``results/*.md`` from the JSON next to it, or only check that they agree.

    Returns:
        The number of Markdown files that are missing or differ.
    """
    stale = 0
    for path in sorted(RESULTS.glob("*.json")):
        markdown = render(json.loads(path.read_text(encoding="utf-8")))
        if markdown is None:
            continue
        target = path.with_suffix(".md")
        current = target.read_text(encoding="utf-8") if target.is_file() else None
        if current != markdown + "\n":
            stale += 1
            if check:
                print(f"{target} does not match {path.name}")
            else:
                write_text(target, markdown + "\n")
                print(f"wrote {target}")
    return stale


def _split(data: Path, check: bool) -> None:
    pairs = read_pairs()
    release = {s: load_release_split(data, s) for s in SPLITS}
    result = split_without_overlap(release, pairs, 0, _device())
    note = (
        f"Two images overlap if their grain correlates with at least {GRAIN_THRESHOLD} at some "
        f"quarter turn and some shift that leaves at least {MIN_OVERLAP:.0%} of the image in "
        f"common, or if they are one of the {len(pairs)} pairs in `{PAIR_LIST.name}`, which were "
        "found by eye. Groups join images that overlap directly or through others, also across "
        "classes, and each group is in one split. Groups above "
        f"{MAX_HELD_OUT_GROUP} images always go to training. A group with images of two classes "
        "counts in both rows. The last column is the split of the dataset release, which this "
        "project no longer uses."
    )
    summary = {"split": result.rows, "note": note, "overlap_groups": result.groups}
    files = {SPLIT_LISTS / f"{s}.txt": "\n".join(result.names[s]) + "\n" for s in SPLITS}
    if check:
        stale = [
            path.name
            for path, text in files.items()
            if not path.is_file() or path.read_text(encoding="utf-8") != text
        ]
        path = RESULTS / "split.json"
        if not path.is_file() or json.loads(path.read_text(encoding="utf-8")) != summary:
            stale.append(path.name)
        if stale:
            raise SystemExit(f"{', '.join(stale)} differ from the images; run `sdi split`")
        print("the split matches the images")
        return
    for path, text in files.items():
        write_text(path, text)
    _write_json("split", summary)
    write_text(RESULTS / "split.md", split_to_markdown(summary) + "\n")
    print(split_to_markdown(summary))


def _baseline(data: Path) -> None:
    svm = HogSvm()
    svm.fit(load_split(data, "train"))
    test = load_split(data, "test")
    _write(
        evaluate("HOG + linear SVM", "test", CLASSES, [s.label for s in test], svm.predict(test)),
        "baseline",
    )


def _evaluate(data: Path, run_dir: Path) -> None:
    test = load_split(data, "test")
    truth = [s.label for s in test]
    probs = probabilities(load(run_dir / "model.pt", _device()), test, _device())
    predicted = [int(i) for i in probs.argmax(axis=1)]
    _write(evaluate("ResNet18", "test", CLASSES, truth, predicted), "resnet18")
    _write_json(
        "resnet18_predictions",
        [
            {
                "image": s.path.name,
                "label": CLASSES[s.label],
                "predicted": CLASSES[p],
                "probabilities": [round(float(v), 6) for v in row],
            }
            for s, p, row in zip(test, predicted, probs, strict=True)
        ],
    )
    onnx_path = export_onnx(load(run_dir / "model.pt"), run_dir / "model.onnx")
    onnx_predicted, latency = OnnxClassifier(onnx_path).predict(test)
    extra = {
        "median_latency_ms": round(latency, 2),
        "latency_device": f"ONNX Runtime CPU, batch 1, {platform.processor() or 'unknown'}",
    }
    _write(
        evaluate("ResNet18 (ONNX)", "test", CLASSES, truth, onnx_predicted), "resnet18_onnx", extra
    )
    print(f"median latency {latency:.2f} ms per image on the CPU")


def _seeds(data: Path, run_dirs: list[Path]) -> None:
    test = load_split(data, "test")
    truth = [s.label for s in test]
    seeds, reports = [], []
    for run_dir in run_dirs:
        config = run_dir / "config.json"
        if not config.is_file():
            raise SystemExit(f"{config} is missing; it is written by `sdi train`")
        seed = int(json.loads(config.read_text(encoding="utf-8"))["seed"])
        probs = probabilities(load(run_dir / "model.pt", _device()), test, _device())
        result = evaluate("ResNet18", "test", CLASSES, truth, [int(i) for i in probs.argmax(1)])
        history = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
        _write_json(f"seeds/seed{seed}", result.to_dict() | {"seed": seed, "history": history})
        seeds.append(seed)
        reports.append(result)
    order = sorted(range(len(seeds)), key=seeds.__getitem__)
    summary = summarize_seeds([seeds[i] for i in order], [reports[i] for i in order])
    _write_json("seeds", {"model": "ResNet18", "summary": summary.to_dict()})
    markdown = seeds_to_markdown("ResNet18", summary)
    write_text(RESULTS / "seeds.md", markdown + "\n")
    print(markdown)


def _load_report(name: str) -> Report:
    return Report.from_dict(json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8")))


def _histories() -> dict[int, list[dict[str, float]]]:
    return {
        int(d["seed"]): d["history"]
        for d in (
            json.loads(p.read_text(encoding="utf-8"))
            for p in sorted((RESULTS / "seeds").glob("seed*.json"))
        )
    }


def _predictions() -> list[dict[str, Any]]:
    predictions: list[dict[str, Any]] = json.loads(
        (RESULTS / "resnet18_predictions.json").read_text(encoding="utf-8")
    )
    return predictions


def _gradcam_choice(predictions: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The first correct test image of each class, then every misclassified one."""
    correct: dict[str, dict[str, Any]] = {}
    for p in predictions:
        if p["label"] == p["predicted"]:
            correct.setdefault(p["label"], p)
    chosen = [correct[c] for c in CLASSES if c in correct]
    return chosen + [p for p in predictions if p["label"] != p["predicted"]]


def _write_manifest() -> None:
    """Write ``page/figures.json`` for every page figure that is on disk, with its texts."""
    import figkit  # noqa: PLC0415

    from sdi import figures  # noqa: PLC0415

    baseline, resnet = _load_report("baseline"), _load_report("resnet18")
    chosen = _gradcam_choice(_predictions())
    wrong = sum(p["label"] != p["predicted"] for p in chosen)
    robustness = json.loads((RESULTS / "robustness.json").read_text(encoding="utf-8"))
    pages = {
        "confusion": (figures.confusion_captions(baseline, resnet), figkit.SVG),
        "per_class_f1": (figures.per_class_captions(baseline, resnet), figkit.SVG),
        "training": (figures.training_captions(_histories()), figkit.SVG),
        "gradcam": (figures.gradcam_captions(len(chosen), wrong), figures.PHOTO[0]),
        "robustness": (figures.robustness_captions(robustness), figkit.SVG),
    }
    entries = []
    for name, (captions, output) in pages.items():
        try:
            entries.append(figkit.page_entry(PAGE, name, captions, output))
        except FileNotFoundError as error:
            # Grad-CAM needs the trained model, so `sdi figures` alone may not have written it.
            print(f"skipped {name} in the manifest: {error}")
    print(f"wrote {figkit.write_manifest(PAGE, entries)}")


def _write_page(name: str, draw: Any, outputs: Sequence[Any] | None = None) -> None:
    """Write ``name`` without its title in each language, for the portfolio.

    The texts go into ``figures.json`` with :func:`_write_manifest`, which reads the files back.
    """
    import figkit  # noqa: PLC0415

    from sdi import figures  # noqa: PLC0415

    for code in figures.LANGUAGES:
        for path in figkit.render(
            PAGE, name, draw, outputs or (figkit.SVG,), language=code, headless=True
        ):
            print(f"wrote {path}")


def _figures(data: Path) -> None:
    # Imported here so that the other commands do not load matplotlib.
    import figkit  # noqa: PLC0415

    from sdi import figures  # noqa: PLC0415

    test = load_split(data, "test")
    baseline, resnet = _load_report("baseline"), _load_report("resnet18")
    histories = _histories()
    paths = {s.path.name: s.path for s in test}
    errors = [
        figures.Prediction(
            paths[p["image"]],
            p["label"],
            p["predicted"],
            max(p["probabilities"]),
        )
        for p in _predictions()
        if p["label"] != p["predicted"]
    ]
    if not errors:
        print("no misclassified test image, so no errors figure")
    robustness = json.loads((RESULTS / "robustness.json").read_text(encoding="utf-8"))
    # Photographs are WebP and PNG, charts SVG and PNG.
    jobs = {
        "samples": (figures.samples_figure(test), figures.PHOTO),
        "confusion": (figures.confusion_figure([baseline, resnet]), figures.CHART),
        "per_class_f1": (figures.per_class_figure(baseline, resnet), figures.CHART),
        "training": (figures.training_figure(histories), figures.CHART),
        **({"errors": (figures.errors_figure(errors), figures.PHOTO)} if errors else {}),
        "robustness": (figures.robustness_figure(robustness, columns=4), figures.CHART),
    }
    for name, (draw, outputs) in jobs.items():
        for path in figkit.render(FIGURES, name, draw, outputs):
            print(f"wrote {path}")
    # The portfolio shows the charts but not the dataset photographs of samples and errors.
    for name in ("confusion", "per_class_f1", "training", "robustness"):
        _write_page(name, jobs[name][0])
    _write_manifest()


def _gradcam(data: Path, run_dir: Path) -> None:
    import figkit  # noqa: PLC0415

    from sdi import figures  # noqa: PLC0415
    from sdi.gradcam import grad_cam  # noqa: PLC0415

    model = load(run_dir / "model.pt")
    by_name = {s.path.name: s for s in load_split(data, "test")}
    explanations = []
    for p in _gradcam_choice(_predictions()):
        sample = by_name[p["image"]]
        tensor = torch.from_numpy(to_tensor(read_gray(sample.path)))[None]
        explanations.append(
            figures.Explanation(
                path=sample.path,
                label=p["label"],
                predicted=p["predicted"],
                probability=max(p["probabilities"]),
                cam=grad_cam(model, tensor, CLASSES.index(p["predicted"])),
            )
        )
    # One image per class fits into a single row, more would make the images too small.
    columns = len(CLASSES) if len(explanations) <= len(CLASSES) else 5
    draw = figures.gradcam_figure(explanations, columns=columns)
    for path in figkit.render(FIGURES, "gradcam", draw, figures.PHOTO):
        print(f"wrote {path}")
    _write_page("gradcam", draw, (figures.PHOTO[0],))
    _write_manifest()


def _megabytes(path: Path) -> float:
    return path.stat().st_size / 1e6


def _benchmark(data: Path, run_dir: Path, iterations: int) -> None:
    test = load_split(data, "test")
    truth = [s.label for s in test]
    int8 = _int8_model(data, run_dir)
    fp32 = run_dir / "model.onnx"
    int8_predicted, _ = OnnxClassifier(int8).predict(test)
    _write(
        evaluate("ResNet18 (ONNX INT8)", "test", CLASSES, truth, int8_predicted), "resnet18_int8"
    )

    # Every runtime gets the same decoded image and does its own preprocessing, like the C++ one.
    gray = read_gray(test[0].path)
    cpu = f"{platform.processor() or 'unknown CPU'}, {torch.get_num_threads()} threads"
    rows = []
    devices = [torch.device("cpu")] + ([torch.device("cuda")] if torch.cuda.is_available() else [])
    for device in devices:
        model = load(run_dir / "model.pt", device)
        predicted = probabilities(model, test, device).argmax(axis=1)

        def forward(model: torch.nn.Module = model, device: torch.device = device) -> object:
            with torch.inference_mode():
                # .cpu() waits for the GPU, so the time covers the whole inference.
                return model(torch.from_numpy(to_tensor(gray))[None].to(device)).cpu()

        timing = time_call(forward, iterations)
        name = torch.cuda.get_device_name(device) if device.type == "cuda" else cpu
        accuracy = float(np.mean(predicted == truth))
        size = _megabytes(run_dir / "model.pt")
        rows.append(Row(f"PyTorch {device.type.upper()}", name, accuracy, size, *_ms(timing)))
    for label, path in (("ONNX Runtime FP32", fp32), ("ONNX Runtime INT8", int8)):
        session = OnnxClassifier(path)
        predicted_onnx, _ = session.predict(test)

        def run(session: OnnxClassifier = session) -> object:
            return session.probabilities(to_tensor(gray)[None])

        timing = time_call(run, iterations)
        accuracy = float(np.mean(np.array(predicted_onnx) == truth))
        rows.append(Row(label, cpu, accuracy, _megabytes(path), *_ms(timing)))
    cpp = RESULTS / "benchmark_cpp.json"
    if cpp.is_file():
        c = json.loads(cpp.read_text(encoding="utf-8"))
        where = f"same CPU, Docker on WSL2, {c['threads']} threads"
        rows.append(Row(c["runtime"], where, None, _megabytes(fp32), c["median_ms"], c["p95_ms"]))
    note = (
        f"Batch 1, with one test image decoded beforehand. Preprocessing and inference are timed "
        f"together over {iterations} calls after 20 warm-up calls. The C++ classifier reads the "
        "FP32 model and matches ONNX Runtime in the parity test, so its accuracy was not measured "
        "separately."
    )
    _write_json("benchmark", {"benchmark": [r.to_dict() for r in rows], "note": note})
    markdown = benchmark_to_markdown([r.to_dict() for r in rows], note)
    write_text(RESULTS / "benchmark.md", markdown + "\n")
    print(markdown)


def _ms(timing: Timing) -> tuple[float, float]:
    return timing.median_ms, timing.p95_ms


def _int8_model(data: Path, run_dir: Path) -> Path:
    fp32, int8 = run_dir / "model.onnx", run_dir / "model_int8.onnx"
    if not fp32.is_file():
        export_onnx(load(run_dir / "model.pt"), fp32)
    return quantize_onnx(fp32, int8, calibration_samples(load_split(data, "train")))


def _robustness(data: Path, run_dir: Path) -> None:
    import figkit  # noqa: PLC0415

    from sdi import figures  # noqa: PLC0415

    test = load_split(data, "test")
    svm = HogSvm()
    svm.fit(load_split(data, "train"))
    model = load(run_dir / "model.pt", _device())
    int8 = OnnxClassifier(_int8_model(data, run_dir))

    def resnet(images: Sequence[Image]) -> list[int]:
        return [int(i) for i in image_probabilities(model, images, _device()).argmax(axis=1)]

    def quantised(images: Sequence[Image]) -> list[int]:
        tensors = np.stack([to_tensor(i) for i in images])
        return [int(i) for i in int8.probabilities(tensors).argmax(axis=1)]

    result = evaluate_robustness(
        [read_gray(s.path) for s in test],
        [s.label for s in test],
        {"HOG + linear SVM": svm.predict_images, "ResNet18": resnet, "ResNet18 INT8": quantised},
    )
    _write_json("robustness", result)
    markdown = robustness_to_markdown(result)
    write_text(RESULTS / "robustness.md", markdown + "\n")
    print(markdown)
    draw = figures.robustness_figure(result, columns=4)
    for path in figkit.render(FIGURES, "robustness", draw, figures.CHART):
        print(f"wrote {path}")
    _write_page("robustness", draw)
    _write_manifest()


def _detect_evaluate(data: Path, run_dirs: list[Path]) -> None:
    import figkit  # noqa: PLC0415

    from sdi import figures  # noqa: PLC0415

    test = load_split(data, "test")
    truth = [load_boxes(s) for s in test]
    images = [read_gray(s.path) for s in test]
    runs = []
    for run_dir in run_dirs:
        config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        history = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
        found = detect(
            RawDetector(load_detector(run_dir / "model.pt", _device())).to(_device()),
            images,
            _device(),
        )
        result = average_precision(truth, found, CLASSES)
        runs.append({"seed": int(config["seed"]), **result.to_dict(), "history": history})
        if run_dir == run_dirs[0]:
            draw = figures.detections_figure(test, truth, found)
            for path in figkit.render(FIGURES, "detections", draw, figures.PHOTO):
                print(f"wrote {path}")
    labels = np.concatenate([b.labels for b in truth])
    summary = {
        "model": "FCOS with ResNet18",
        "split": "test",
        "images": len(test),
        "boxes": len(labels),
        "class_boxes": {c: int(np.sum(labels == i)) for i, c in enumerate(CLASSES)},
        "detection": sorted(runs, key=lambda r: r["seed"]),
        "note": (
            "AP50 counts a detection as correct from an IoU of 0.5, AP50-95 is the COCO mean over "
            "the thresholds from 0.5 to 0.95. Values are the mean and the standard deviation over "
            "the seeds. Each run keeps the epoch with the best validation AP50-95."
        ),
    }
    _write_json("detection", summary)
    write_text(RESULTS / "detection.md", detection_to_markdown(summary) + "\n")
    print(detection_to_markdown(summary))


def _detect_benchmark(data: Path, run_dir: Path, iterations: int) -> None:
    test = load_split(data, "test")
    truth = [load_boxes(s) for s in test]
    images = [read_gray(s.path) for s in test]
    weights = run_dir / "model.pt"
    fp32 = export_detector(load_detector(weights), run_dir / "model.onnx")
    cpu = f"{platform.processor() or 'unknown CPU'}, {torch.get_num_threads()} threads"
    runtimes: list[tuple[str, str, Path, Callable[[Tensor], RawOutput]]] = [
        ("ONNX Runtime FP32", cpu, fp32, OnnxDetector(fp32))
    ]
    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_name()
        model = RawDetector(load_detector(weights, _device())).to(_device()).eval()

        def pytorch(tensor: Tensor) -> RawOutput:
            with torch.inference_mode():
                scores, corners = model(torch.from_numpy(tensor)[None].to(_device()))
                return scores[0].cpu().numpy(), corners[0].cpu().numpy()

        runtimes.append(("PyTorch CUDA FP32", gpu, weights, pytorch))
        half = export_detector(load_detector(weights), run_dir / "model_fp16.onnx", half=True)
        try:
            for name, source in (("FP32", fp32), ("FP16", half)):
                engine = build_engine(source, source.with_suffix(".engine"))
                runtimes.append((f"TensorRT {name}", gpu, engine, TensorRtDetector(engine)))
        except RuntimeUnavailableError as error:
            raise SystemExit(str(error)) from error
    rows = []
    for name, device, path, run in runtimes:
        found = [select(*run(to_detection_tensor(i))) for i in images]
        result = average_precision(truth, found, CLASSES)

        def call(run: Callable[[Tensor], RawOutput] = run) -> object:
            return select(*run(to_detection_tensor(images[0])))

        timing = time_call(call, iterations)
        rows.append(
            {
                "runtime": name,
                "device": device,
                "ap": round(result.ap, 4),
                "ap50": round(result.ap50, 4),
                "size_mb": round(_megabytes(path), 2),
                "median_ms": round(timing.median_ms, 2),
                "p95_ms": round(timing.p95_ms, 2),
            }
        )
    note = (
        "Batch 1, with one test image decoded beforehand. Preprocessing, inference, the copy to "
        "and from the GPU and non-maximum suppression are timed together over "
        f"{iterations} calls after 20 warm-up calls. Average precision is from the full test "
        "split through the same runtime."
    )
    markdown = detection_benchmark_to_markdown(rows, note)
    print(markdown)
    if not torch.cuda.is_available():
        print("Not stored in results/, because the GPU runtimes are missing without CUDA.")
        return
    _write_json("detection_benchmark", {"detection_benchmark": rows, "note": note})
    write_text(RESULTS / "detection_benchmark.md", markdown + "\n")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sdi", description="Steel surface defect classification and detection on NEU-DET."
    )
    parser.add_argument("--data", type=Path, default=DATA, help="dataset directory")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("download", help="download NEU-DET at the pinned revision and verify it")
    split_cmd = sub.add_parser(
        "split", help="split the images again, with overlapping ones in the same split"
    )
    split_cmd.add_argument("--check", action="store_true", help="fail if the lists would change")
    sub.add_parser("baseline", help="train HOG + linear SVM and evaluate it on the test split")
    train_cmd = sub.add_parser("train", help="fine-tune ResNet18, best epoch by validation F1")
    train_cmd.add_argument("--epochs", type=int, default=TrainConfig().epochs)
    train_cmd.add_argument("--seed", type=int, default=TrainConfig().seed)
    train_cmd.add_argument("--run-dir", type=Path, default=RUNS, help="output directory")
    train_cmd.add_argument(
        "--corruption-augmentation",
        action=argparse.BooleanOptionalAction,
        default=TrainConfig().corruption_augmentation,
        help="also augment with blur, noise and JPEG compression (default: on)",
    )
    eval_cmd = sub.add_parser("evaluate", help="evaluate a model with PyTorch and ONNX Runtime")
    eval_cmd.add_argument("--run-dir", type=Path, default=RUNS)
    seeds_cmd = sub.add_parser("seeds", help="evaluate runs of different seeds, mean and std")
    seeds_cmd.add_argument("run_dirs", type=Path, nargs="+", metavar="RUN_DIR")
    export_cmd = sub.add_parser("export", help="export model.pt to model.onnx")
    export_cmd.add_argument("--run-dir", type=Path, default=RUNS)
    report_cmd = sub.add_parser("report", help="render results/*.md from results/*.json")
    report_cmd.add_argument("--check", action="store_true", help="fail if a file is stale")
    sub.add_parser("figures", help="render the figures to docs/figures/, light and dark")
    gradcam_cmd = sub.add_parser("gradcam", help="render Grad-CAM maps to docs/figures/")
    gradcam_cmd.add_argument("--run-dir", type=Path, default=RUNS)
    bench_cmd = sub.add_parser(
        "benchmark", help="quantise to INT8 and time each runtime on one image"
    )
    bench_cmd.add_argument("--run-dir", type=Path, default=RUNS)
    bench_cmd.add_argument("--iterations", type=int, default=200)
    robust_cmd = sub.add_parser(
        "robustness", help="accuracy of all models on corrupted test images"
    )
    robust_cmd.add_argument("--run-dir", type=Path, default=RUNS)
    detect_train = sub.add_parser(
        "detect-train", help="train the FCOS detector, best epoch by validation AP"
    )
    detect_train.add_argument("--epochs", type=int, default=DetectionConfig().epochs)
    detect_train.add_argument("--seed", type=int, default=DetectionConfig().seed)
    detect_train.add_argument("--run-dir", type=Path, default=DETECTOR, help="output directory")
    detect_eval = sub.add_parser(
        "detect-evaluate", help="average precision of detector runs on the test split"
    )
    detect_eval.add_argument("run_dirs", type=Path, nargs="+", metavar="RUN_DIR")
    detect_bench = sub.add_parser(
        "detect-benchmark", help="time the detector in PyTorch, ONNX Runtime and TensorRT"
    )
    detect_bench.add_argument("--run-dir", type=Path, default=DETECTOR)
    detect_bench.add_argument("--iterations", type=int, default=200)
    fixture = sub.add_parser("parity-fixture", help="write the fixture of the C++ parity test")
    fixture.add_argument("directory", type=Path)
    return parser


def _download(args: argparse.Namespace) -> None:
    fetched = download(args.data, progress=lambda n: print(f"\r{n} files checked", end=""))
    print(f"\n{fetched} files downloaded to {args.data}")


def _train(args: argparse.Namespace) -> None:
    config = TrainConfig(
        epochs=args.epochs, seed=args.seed, corruption_augmentation=args.corruption_augmentation
    )
    train(load_split(args.data, "train"), load_split(args.data, "val"), args.run_dir, config)


def _detect_train(args: argparse.Namespace) -> None:
    train_detector(
        load_split(args.data, "train"),
        load_split(args.data, "val"),
        args.run_dir,
        DetectionConfig(epochs=args.epochs, seed=args.seed),
    )


def _report(args: argparse.Namespace) -> None:
    stale = report(args.check)
    if args.check and stale:
        raise SystemExit(f"{stale} results file(s) are stale; run `sdi report`")


COMMANDS: dict[str, Callable[[argparse.Namespace], object]] = {
    "download": _download,
    "split": lambda a: _split(a.data, a.check),
    "baseline": lambda a: _baseline(a.data),
    "train": _train,
    "evaluate": lambda a: _evaluate(a.data, a.run_dir),
    "seeds": lambda a: _seeds(a.data, a.run_dirs),
    "export": lambda a: print(export_onnx(load(a.run_dir / "model.pt"), a.run_dir / "model.onnx")),
    "report": _report,
    "figures": lambda a: _figures(a.data),
    "gradcam": lambda a: _gradcam(a.data, a.run_dir),
    "benchmark": lambda a: _benchmark(a.data, a.run_dir, a.iterations),
    "robustness": lambda a: _robustness(a.data, a.run_dir),
    "detect-train": _detect_train,
    "detect-evaluate": lambda a: _detect_evaluate(a.data, a.run_dirs),
    "detect-benchmark": lambda a: _detect_benchmark(a.data, a.run_dir, a.iterations),
    "parity-fixture": lambda a: print(parity_fixture(a.directory)),
}


def main(argv: list[str] | None = None) -> None:
    """Run one command."""
    args = _parser().parse_args(argv)
    COMMANDS[args.command](args)
