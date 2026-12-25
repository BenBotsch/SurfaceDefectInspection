import hashlib
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from sdi.dataset import (
    CLASSES,
    DatasetError,
    RemoteFile,
    download,
    label_of,
    load_release_split,
    load_split,
)

JPEG = b"\xff\xd8 not really a jpeg"


def test_label_comes_from_the_class_prefix() -> None:
    assert label_of("crazing_1") == 0
    assert label_of("rolled-in_scale_12") == CLASSES.index("rolled-in_scale")
    assert label_of("pitted_surface_7.jpg") == CLASSES.index("pitted_surface")


@pytest.mark.parametrize("name", ["rust_3", "crazing", "scratches_x"])
def test_unknown_names_are_an_error(name: str) -> None:
    with pytest.raises(DatasetError):
        label_of(name)


def test_release_split_lists_images_in_file_order(tmp_path: Path) -> None:
    (tmp_path / "ImageSets").mkdir()
    (tmp_path / "ImageSets" / "val.txt").write_text("scratches_2\ncrazing_1\n")
    (tmp_path / "images" / "val").mkdir(parents=True)
    for name in ("scratches_2", "crazing_1"):
        (tmp_path / "images" / "val" / f"{name}.jpg").write_bytes(JPEG)

    samples = load_release_split(tmp_path, "val")

    assert [(s.path.name, s.label) for s in samples] == [
        ("scratches_2.jpg", 5),
        ("crazing_1.jpg", 0),
    ]


def test_missing_release_split_says_to_download(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match="sdi download"):
        load_release_split(tmp_path, "train")


def test_split_finds_images_in_the_folders_of_the_release(tmp_path: Path) -> None:
    lists = tmp_path / "lists"
    lists.mkdir()
    (lists / "test.txt").write_text("scratches_2\ncrazing_1\n")
    for folder, name in (("train", "scratches_2"), ("val", "crazing_1")):
        (tmp_path / "images" / folder).mkdir(parents=True)
        (tmp_path / "images" / folder / f"{name}.jpg").write_bytes(JPEG)

    samples = load_split(tmp_path, "test", lists)

    assert [(s.path.parent.name, s.path.name) for s in samples] == [
        ("train", "scratches_2.jpg"),
        ("val", "crazing_1.jpg"),
    ]


def test_missing_image_or_list_is_an_error(tmp_path: Path) -> None:
    (tmp_path / "test.txt").write_text("crazing_1\n")

    with pytest.raises(DatasetError, match="sdi download"):
        load_split(tmp_path, "test", tmp_path)
    with pytest.raises(DatasetError, match="sdi split"):
        load_split(tmp_path, "val", tmp_path)


@pytest.mark.parametrize("listing", ["", "crazing_1\ncrazing_1\n"])
def test_empty_list_or_repeated_image_is_an_error(tmp_path: Path, listing: str) -> None:
    (tmp_path / "test.txt").write_text(listing)

    with pytest.raises(DatasetError, match="empty or names an image twice"):
        load_split(tmp_path, "test", tmp_path)


def blob_oid(content: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(content) + content, usedforsecurity=False).hexdigest()


def fake_hub(
    content: dict[str, bytes],
    sha: dict[str, str] | None = None,
    oid: dict[str, str | None] | None = None,
) -> httpx.Client:
    """A Hub that lists ``content`` two entries per page and serves the files.

    Images are LFS files with a SHA-256; every file also has its Git blob hash, as on the Hub.
    ``sha`` and ``oid`` override the listed checksums; an ``oid`` of None omits it.
    """
    sha = sha or {
        p: hashlib.sha256(c).hexdigest() for p, c in content.items() if p.endswith(".jpg")
    }
    oids = {p: blob_oid(c) for p, c in content.items()} | (oid or {})

    def handle(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if "/api/datasets/" in path:
            folder = path.split("/tree/")[1].split("/", 1)[1]
            entries: list[dict[str, Any]] = [
                {"type": "file", "path": p}
                | ({"lfs": {"oid": sha[p]}} if p in sha else {})
                | ({"oid": oids[p]} if oids[p] else {})
                for p in content
                if p.rsplit("/", 1)[0] == folder
            ]
            page = int(request.url.params.get("cursor", "0"))
            headers = {}
            if page + 2 < len(entries):
                headers["Link"] = (
                    f'<{request.url.copy_merge_params({"cursor": page + 2})}>; rel="next"'
                )
            return httpx.Response(
                200, content=json.dumps(entries[page : page + 2]), headers=headers
            )
        return httpx.Response(200, content=content[path.split("/", 6)[6]])

    return httpx.Client(transport=httpx.MockTransport(handle))


def test_download_follows_pages_and_skips_files_that_match(tmp_path: Path) -> None:
    content = {
        "ImageSets/train.txt": b"crazing_1\ncrazing_2\ncrazing_3\n",
        "images/train/crazing_1.jpg": b"1",
        "images/train/crazing_2.jpg": b"2",
        "images/train/crazing_3.jpg": b"3",
    }

    assert download(tmp_path, fake_hub(content)) == 4
    assert (tmp_path / "images/train/crazing_3.jpg").read_bytes() == b"3"
    assert len(load_release_split(tmp_path, "train")) == 3
    assert download(tmp_path, fake_hub(content)) == 0


def test_download_refuses_a_file_with_the_wrong_hash(tmp_path: Path) -> None:
    content = {"images/train/crazing_1.jpg": b"tampered"}

    with pytest.raises(DatasetError, match="SHA-256"):
        download(tmp_path, fake_hub(content, {"images/train/crazing_1.jpg": "0" * 64}))
    assert not (tmp_path / "images/train/crazing_1.jpg").exists()


def test_download_checks_files_without_lfs_hash_by_git_blob_hash(tmp_path: Path) -> None:
    content = {"ImageSets/train.txt": b"crazing_1\n"}

    with pytest.raises(DatasetError, match="blob hash"):
        download(tmp_path, fake_hub(content, oid={"ImageSets/train.txt": "0" * 40}))
    assert not (tmp_path / "ImageSets/train.txt").exists()


def test_download_refuses_a_file_without_any_checksum(tmp_path: Path) -> None:
    content = {"ImageSets/train.txt": b"crazing_1\n"}

    with pytest.raises(DatasetError, match="no checksum"):
        download(tmp_path, fake_hub(content, oid={"ImageSets/train.txt": None}))
    assert not (tmp_path / "ImageSets/train.txt").exists()


def test_download_replaces_a_truncated_split_list(tmp_path: Path) -> None:
    content = {"ImageSets/train.txt": b"crazing_1\ncrazing_2\n"}
    (tmp_path / "ImageSets").mkdir()
    (tmp_path / "ImageSets/train.txt").write_bytes(b"crazing_1\n")

    assert download(tmp_path, fake_hub(content)) == 1
    assert (tmp_path / "ImageSets/train.txt").read_bytes() == content["ImageSets/train.txt"]
    assert list(tmp_path.rglob("*.part")) == []


def test_download_refuses_a_path_outside_the_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "data"
    monkeypatch.setattr(
        "sdi.dataset.remote_files", lambda _: iter([RemoteFile("../escape.jpg", None, "0" * 40)])
    )

    with pytest.raises(DatasetError, match="outside"):
        download(root, fake_hub({}))
    assert not (tmp_path / "escape.jpg").exists()
