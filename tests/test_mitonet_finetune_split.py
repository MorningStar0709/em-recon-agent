"""Pure-Python tests for MitoNet fine-tune volume pairing and split selection."""

from __future__ import annotations

from pathlib import Path

import pytest

from em_recon_agent.scripts._mitonet_finetune_wrapper import (
    pair_data_files,
    split_volume_pairs,
)


def _pairs(*names: str) -> list[tuple[Path, Path]]:
    return [(Path("images") / f"{name}.tif", Path("labels") / f"{name}.tif") for name in names]


def _stems(pairs: list[tuple[Path, Path]]) -> list[str]:
    return [image.stem for image, _ in pairs]


def test_pair_data_files_matches_stems_and_ignores_unpaired_files(tmp_path: Path) -> None:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    for name in ("vol_b.tif", "vol_a.tif", "unpaired.tif", "notes.txt"):
        (images / name).touch()
    for name in ("vol_a.tif", "vol_b.tif", "label_only.tif"):
        (labels / name).touch()

    pairs = pair_data_files(images, labels)

    assert _stems(pairs) == ["vol_a", "vol_b"]


def test_explicit_train_and_val_ids_are_disjoint() -> None:
    pairs = _pairs("vol_a", "vol_b", "vol_c", "vol_d")

    train, val = split_volume_pairs(pairs, train_ids="vol_a,vol_b", val_ids="vol_c")

    assert _stems(train) == ["vol_a", "vol_b"]
    assert _stems(val) == ["vol_c"]


def test_val_ids_without_train_ids_uses_remaining_pairs() -> None:
    pairs = _pairs("vol_a", "vol_b", "vol_c", "vol_d")

    train, val = split_volume_pairs(pairs, val_ids="vol_d")

    assert _stems(train) == ["vol_a", "vol_b", "vol_c"]
    assert _stems(val) == ["vol_d"]


def test_overlapping_train_and_val_ids_are_rejected() -> None:
    pairs = _pairs("vol_a", "vol_b", "vol_c")

    with pytest.raises(ValueError, match="overlap"):
        split_volume_pairs(pairs, train_ids="vol_a", val_ids="vol_a,vol_b")


def test_train_ids_only_preserves_legacy_non_train_validation_behavior() -> None:
    pairs = _pairs("vol_a", "vol_b", "vol_c", "vol_d")

    train, val = split_volume_pairs(pairs, train_ids="vol_a,vol_c")

    assert _stems(train) == ["vol_a", "vol_c"]
    assert _stems(val) == ["vol_b", "vol_d"]


def test_ratio_split_preserves_legacy_final_slice_behavior() -> None:
    pairs = _pairs("vol_a", "vol_b", "vol_c", "vol_d", "vol_e")

    train, val = split_volume_pairs(pairs, val_ratio=0.25)

    assert _stems(train) == ["vol_a", "vol_b", "vol_c", "vol_d"]
    assert _stems(val) == ["vol_e"]


def test_ratio_split_keeps_at_least_one_validation_pair() -> None:
    pairs = _pairs("vol_a", "vol_b")

    train, val = split_volume_pairs(pairs, val_ratio=0.01)

    assert _stems(train) == ["vol_a"]
    assert _stems(val) == ["vol_b"]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"train_ids": "missing"}, "matched no volumes"),
        ({"val_ids": "missing"}, "matched no volumes"),
        ({"val_ids": "vol_a,vol_b"}, "No training volumes"),
    ],
)
def test_invalid_id_selections_fail_clearly(
    kwargs: dict[str, str], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        split_volume_pairs(_pairs("vol_a", "vol_b"), **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"train_ids": "vol_a,vol_typo", "val_ids": "vol_b"},
        {"train_ids": "vol_a", "val_ids": "vol_b,val_typo"},
        {"train_ids": "vol_a,train_typo"},
    ],
)
def test_partially_unknown_ids_are_rejected(kwargs: dict[str, str]) -> None:
    with pytest.raises(ValueError, match="unknown volume ID"):
        split_volume_pairs(_pairs("vol_a", "vol_b", "vol_c"), **kwargs)
