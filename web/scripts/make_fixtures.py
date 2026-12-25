"""Write the reference values of the web tests with the Python code of this project.

    uv run python web/scripts/make_fixtures.py          # preprocessing fixtures and classes
    uv run python web/scripts/make_fixtures.py --model  # also sample and test split probabilities

``--model`` needs ``web/public/model/model_int8.onnx``. The probabilities of the whole test split
go to ``web/e2e/full-split/`` and need the downloaded dataset.
"""

import base64
import json
import sys
from pathlib import Path

import numpy as np

from sdi.dataset import CLASSES
from sdi.export import OnnxClassifier
from sdi.preprocess import MEAN, SIZE, STD, read_gray, to_tensor

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "web"
FIXTURES = WEB / "tests" / "fixtures"
# Up, down, not square, exact halving and a single row (width, height).
SIZES = [(200, 200), (300, 260), (448, 448), (97, 131), (640, 224), (5, 1)]


def _encode(array: np.ndarray) -> str:
    return base64.b64encode(array.tobytes()).decode("ascii")


def write_preprocessing_fixtures() -> None:
    """Inputs and results per size, the normalised value of every grey level and the classes."""
    rng = np.random.default_rng(0)
    for width, height in SIZES:
        image = rng.integers(0, 256, (height, width), dtype=np.uint8)
        # Back to grey levels from the real preprocessing, so a change to it reaches the web tests.
        resized = np.rint((to_tensor(image)[0] * STD + MEAN) * 255).astype(np.uint8)
        case = {"width": width, "height": height, "input": _encode(image)}
        case["resized"] = _encode(np.asarray(resized))
        (FIXTURES / f"resize-{width}x{height}.json").write_text(json.dumps(case) + "\n")
    levels = [float(to_tensor(np.full((SIZE, SIZE), v, np.uint8))[0, 0, 0]) for v in range(256)]
    (FIXTURES / "levels.json").write_text(json.dumps(levels) + "\n")
    (WEB / "src" / "classes.json").write_text(json.dumps(list(CLASSES)) + "\n")


def write_probabilities() -> None:
    """What ONNX Runtime returns for the sample images and, if present, the test split."""
    model = OnnxClassifier(WEB / "public" / "model" / "model_int8.onnx")

    def probabilities(path: Path) -> list[float]:
        return [float(p) for p in model.probabilities(to_tensor(read_gray(path))[np.newaxis])[0]]

    samples = {p.name: probabilities(p) for p in sorted((WEB / "public/samples").glob("*.jpg"))}
    (WEB / "e2e" / "expected.json").write_text(json.dumps(samples, indent=2) + "\n")

    images = {p.stem: p for p in (ROOT / "data" / "neu-det" / "images").rglob("*.jpg")}
    if not images:
        return
    names = (ROOT / "src" / "sdi" / "splits" / "test.txt").read_text().split()
    paths = [images[Path(name).stem] for name in names]
    full = WEB / "e2e" / "full-split"
    full.mkdir(exist_ok=True)
    expected = {str(p.resolve()): probabilities(p) for p in paths}
    (full / "expected.json").write_text(json.dumps(expected) + "\n")


if __name__ == "__main__":
    FIXTURES.mkdir(parents=True, exist_ok=True)
    write_preprocessing_fixtures()
    if "--model" in sys.argv:
        write_probabilities()
