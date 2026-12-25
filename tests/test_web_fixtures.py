"""The web demo is tested against files written from Python. They must not go stale.

After a failure run ``uv run python web/scripts/make_fixtures.py`` and then ``npm test`` in
``web/``, which fails until ``web/src/preprocess.ts`` follows the change. CI also writes all
reference values anew before the web tests, which covers reading the image files.
"""

import base64
import json
from pathlib import Path

import numpy as np
import pytest

from sdi.dataset import CLASSES
from sdi.preprocess import SIZE, to_tensor

WEB = Path(__file__).parents[1] / "web"
CASES = sorted((WEB / "tests" / "fixtures").glob("resize-*.json"))


def test_there_are_resize_fixtures() -> None:
    assert CASES


@pytest.mark.parametrize("path", CASES, ids=lambda p: p.stem)
def test_resize_fixture_matches_the_python_preprocessing(path: Path) -> None:
    case = json.loads(path.read_text())
    flat = np.frombuffer(base64.b64decode(case["input"]), np.uint8)
    image = flat.reshape(case["height"], case["width"])
    resized = np.frombuffer(base64.b64decode(case["resized"]), np.uint8).reshape(SIZE, SIZE)
    levels = np.asarray(
        json.loads((WEB / "tests" / "fixtures" / "levels.json").read_text()), np.float32
    )

    np.testing.assert_array_equal(to_tensor(image)[0], levels[resized])


def test_web_classes_match() -> None:
    assert json.loads((WEB / "src" / "classes.json").read_text()) == list(CLASSES)
