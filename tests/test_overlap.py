import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from sdi import cli
from sdi.dataset import CLASSES, SPLIT_LISTS, SPLITS, DatasetError, Sample, Split, label_of
from sdi.overlap import (
    GRAIN_THRESHOLD,
    HELD_OUT,
    MAX_HELD_OUT_GROUP,
    assign_groups,
    find_overlaps,
    overlap_groups,
    read_pairs,
    similarities,
    split_to_markdown,
    split_without_overlap,
)
from sdi.preprocess import Image


def strip(seed: int, height: int = 64, width: int = 160) -> Image:
    """A synthetic strip with fine random texture."""
    noise = np.random.default_rng(seed).normal(128, 40, (height, width)).astype(np.float32)
    return np.clip(cv2.GaussianBlur(noise, (0, 0), 0.8), 0, 255).astype(np.uint8)


def test_shifted_crops_of_one_strip_agree() -> None:
    first, other = strip(0), strip(1)
    crops = [first[:, 0:64], first[:, 30:94], other[:, 0:64]]

    result = similarities(crops)

    assert result.shape == (3, 3)
    assert np.array_equal(result, result.T)
    assert result[0, 1] >= GRAIN_THRESHOLD
    assert max(result[0, 2], result[1, 2]) < GRAIN_THRESHOLD


def test_comparison_ignores_brightness_and_contrast() -> None:
    first = strip(0)
    darker = (first[8:, 20:84] * 0.4 + 10).astype(np.uint8)

    assert similarities([first[:56, 0:64], darker])[0, 1] >= GRAIN_THRESHOLD


def test_parallel_scratches_from_different_places_do_not_overlap() -> None:
    first, other = strip(0, 100, 100), strip(1, 100, 100)
    for image, bright in ((first, 235), (other, 215)):
        image[:, 40:44] = bright

    assert not find_overlaps([first, other]).any()


def test_shared_area_below_the_minimum_does_not_count() -> None:
    photo = strip(0)

    assert not find_overlaps([photo[:, 0:64], photo[:, 60:124]]).any()


@pytest.mark.parametrize("turns", [0, 1, 2, 3])
def test_turned_and_shifted_copies_overlap(turns: int) -> None:
    first, other = strip(0), strip(1)
    copy = np.rot90(first[:, 20:84], turns).copy()

    overlaps = find_overlaps([first[:, 0:64], other[:, 0:64], copy])

    assert overlaps.tolist() == [[False, False, True], [False] * 3, [True, False, False]]


def test_flat_images_do_not_overlap() -> None:
    flat = np.full((64, 64), 90, dtype=np.uint8)

    assert not find_overlaps([flat, flat, strip(0)[:, :64]]).any()


def test_groups_join_images_through_others() -> None:
    overlaps = np.zeros((5, 5), dtype=np.bool_)
    for a, b in ((0, 3), (3, 4)):
        overlaps[a, b] = overlaps[b, a] = True

    assert sorted(map(sorted, overlap_groups(overlaps))) == [[0, 3, 4], [1], [2]]


def test_assignment_keeps_groups_whole_and_fills_the_held_out_splits() -> None:
    # Two classes with a large group, small groups and single images, and one group with both.
    labels: list[int] = []
    groups: list[list[int]] = []
    for label in (0, 1):
        for size in (40, MAX_HELD_OUT_GROUP + 1, *([4] * 20), *([1] * 30)):
            groups.append(list(range(len(labels), len(labels) + size)))
            labels += [label] * size
    groups.append([len(labels), len(labels) + 1])
    labels += [0, 1]

    result = assign_groups(groups, labels, np.random.default_rng(0))

    for split in ("val", "test"):
        assert np.bincount([labels[i] for i in result[split]]).tolist() == [HELD_OUT] * 2
    assert sorted(i for split in SPLITS for i in result[split]) == list(range(len(labels)))
    for group in groups:
        owners = [split for split in SPLITS if set(group) & set(result[split])]
        assert len(owners) == 1
        assert owners == ["train"] or len(group) <= MAX_HELD_OUT_GROUP


def test_assignment_fails_without_enough_small_groups() -> None:
    groups = [list(range(200)), [200, 201]]

    with pytest.raises(ValueError, match="do not fill"):
        assign_groups(groups, [0] * 202, np.random.default_rng(0), attempts=10)


def release_of_strips(tmp_path: Path) -> dict[Split, list[Sample]]:
    """Four strips per class, each with one crop in the training and one in the test split."""
    release: dict[Split, list[Sample]] = {split: [] for split in SPLITS}
    for label, cls in enumerate(CLASSES):
        for number in range(4):
            image = strip(1000 * label + number, 96, 144)
            for offset, split in enumerate(("train", "test")):
                path = tmp_path / f"{cls}_{2 * number + offset}.jpg"
                crop = image[:, 48 * offset : 48 * offset + 96]
                cv2.imwrite(str(path), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                release[split].append(Sample(path, label))  # type: ignore[index]
    return release


def test_split_is_reproducible_and_separates_no_strip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("sdi.overlap.HELD_OUT", 2)
    release = release_of_strips(tmp_path)

    result = split_without_overlap(release, seed=0)

    assert result == split_without_overlap(release, seed=0)
    where = {name: split for split in SPLITS for name in result.names[split]}
    assert len(where) == 48
    for cls in CLASSES:
        assert all(where[f"{cls}_{2 * i}"] == where[f"{cls}_{2 * i + 1}"] for i in range(4))
    assert [row["release_test_overlapping"] for row in result.rows] == [4] * 6 + [24]
    assert [row["groups"] for row in result.rows] == [4] * 6 + [24]
    assert len(result.groups) == 24
    markdown = split_to_markdown({"split": result.rows, "note": "A note."})
    assert "| total | 48 | 24 | 2 | 0 | 6 | 6 | 24 |" in markdown
    assert markdown.endswith("A note.")


def test_crops_of_one_strip_under_two_classes_stay_together(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("sdi.overlap.HELD_OUT", 2)
    release = release_of_strips(tmp_path)
    for number in (6, 7):  # the last strip of crazing now also appears as inclusion
        crop = (tmp_path / f"crazing_{number}.jpg").read_bytes()
        (tmp_path / f"inclusion_{number}.jpg").write_bytes(crop)

    result = split_without_overlap(release)

    group = ["crazing_6", "crazing_7", "inclusion_6", "inclusion_7"]
    assert group in [sorted(names) for names in result.groups]
    assert sum(bool(set(group) & set(result.names[split])) for split in SPLITS) == 1


def test_listed_pair_joins_the_groups_of_both_images(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("sdi.overlap.HELD_OUT", 2)
    release = release_of_strips(tmp_path)

    result = split_without_overlap(release, [("crazing_0", "crazing_3")])

    assert ["crazing_0", "crazing_1", "crazing_2", "crazing_3"] in result.groups
    assert len(result.groups) == 23


def test_listed_pair_with_an_unknown_image_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match="unknown images: crazing_99"):
        split_without_overlap(release_of_strips(tmp_path), [("crazing_0", "crazing_99")])


@pytest.mark.parametrize("line", ["crazing_1", "crazing_1 crazing_1", "a_1 a_2 a_3", ""])
def test_pair_list_needs_two_different_names_per_line(tmp_path: Path, line: str) -> None:
    path = tmp_path / "pairs.txt"
    path.write_text(f"crazing_1 crazing_2\n{line}\n", encoding="utf-8")

    with pytest.raises(DatasetError, match="two different images"):
        read_pairs(path)


def test_missing_pair_list_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match="missing"):
        read_pairs(tmp_path / "pairs.txt")


def test_split_command_writes_the_lists_and_its_check_finds_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lists, results = tmp_path / "splits", tmp_path / "results"
    lists.mkdir()
    results.mkdir()
    release = release_of_strips(tmp_path)
    monkeypatch.setattr("sdi.overlap.HELD_OUT", 2)
    monkeypatch.setattr(cli, "SPLIT_LISTS", lists)
    monkeypatch.setattr(cli, "RESULTS", results)
    monkeypatch.setattr(cli, "read_pairs", lambda: [("crazing_0", "crazing_3")])
    monkeypatch.setattr(cli, "load_release_split", lambda _, split: release[split])
    command = ["--data", str(tmp_path), "split"]

    cli.main(command)
    cli.main([*command, "--check"])

    assert len((lists / "test.txt").read_text(encoding="utf-8").split()) == 12
    assert (results / "split.md").is_file()
    for path in (lists / "test.txt", results / "split.json"):
        original = path.read_text(encoding="utf-8")
        changed = original.replace("crazing", "patches")
        path.write_text(changed, encoding="utf-8")
        with pytest.raises(SystemExit, match=path.name):
            cli.main([*command, "--check"])
        assert path.read_text(encoding="utf-8") == changed
        path.write_text(original, encoding="utf-8")


def test_versioned_lists_are_stratified_and_separate_no_group() -> None:
    lists = {s: (SPLIT_LISTS / f"{s}.txt").read_text(encoding="utf-8").split() for s in SPLITS}

    names = [name for split in SPLITS for name in lists[split]]
    assert len(names) == len(set(names)) == 1797
    for split in ("val", "test"):
        assert np.bincount([label_of(n) for n in lists[split]]).tolist() == [HELD_OUT] * 6
    # The images are not part of the repository, but the groups found in them are in the results.
    groups = json.loads(Path("results/split.json").read_text(encoding="utf-8"))["overlap_groups"]
    assert groups
    owner = {name: split for split in SPLITS for name in lists[split]}
    assert all(len({owner[name] for name in group}) == 1 for group in groups)
    pairs = read_pairs()
    assert pairs
    assert all(any({a, b} <= set(group) for group in groups) for a, b in pairs)
