"""Read the public UCI archive in memory and identify shared half windows."""

from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np

URL = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
DIGEST = "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"


@dataclass(frozen=True)
class Panel:
    features: np.ndarray
    labels: np.ndarray
    subjects: np.ndarray
    neighbors: tuple[frozenset[int], ...]


def shared_halves(signals, subjects):
    """Index exact blocks by person, retaining all matches including repeated blocks."""
    if signals.ndim != 3 or signals.shape[1] % 2 or not signals.shape[1]:
        raise ValueError("expected an even number of samples per window")
    if len(signals) != len(subjects) or not np.isfinite(signals).all():
        raise ValueError("invalid signals or subject count")
    middle = signals.shape[1] // 2
    groups = defaultdict(set)
    for index, (window, subject) in enumerate(zip(signals, subjects, strict=True)):
        for block in (window[:middle], window[middle:]):
            # Normalize signed zeros. Compare the entire block across all axes.
            key = (int(subject), (block + 0.0).tobytes())
            groups[key].add(index)
    neighbors = [set() for _ in subjects]
    for matches in groups.values():
        if len(matches) > 1:
            for row in matches:
                neighbors[row].update(matches - {row})
    return tuple(frozenset(items) for items in neighbors)


def features(signals):
    """For each channel compute mean, population SD and mean absolute first difference."""
    return np.column_stack((
        signals.mean(axis=1),
        signals.std(axis=1),
        np.abs(np.diff(signals, axis=1)).mean(axis=1),
    ))


def _partition(source, part, n):
    prefix = f"UCI HAR Dataset/{part}/"

    def read(stem, dtype=float):
        with source.open(f"{prefix}{stem}_{part}.txt") as stream:
            return np.loadtxt(stream, dtype=dtype)

    subjects = read("subject", int)
    labels = read("y", int)
    signals = np.stack([
        read(f"Inertial Signals/{kind}_{axis}")
        for kind in ("total_acc", "body_gyro") for axis in "xyz"
    ], axis=-1)
    if subjects.shape != (n,) or labels.shape != (n,) or signals.shape != (n, 128, 6):
        raise ValueError(f"unexpected shapes in {part}")
    if not np.array_equal(np.unique(labels), np.arange(1, 7)):
        raise ValueError("expected all six activities")
    return Panel(features(signals), labels, subjects, shared_halves(signals, subjects))


def load(archive: Path):
    raw = archive.read_bytes()
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError("archive checksum mismatch. Use the UCI dataset 240 outer ZIP.")
    with ZipFile(BytesIO(raw)) as outer:
        with ZipFile(BytesIO(outer.read("UCI HAR Dataset.zip"))) as source:
            train = _partition(source, "train", 7352)
            test = _partition(source, "test", 2947)
    if len(set(train.subjects)) != 21 or len(set(test.subjects)) != 9:
        raise ValueError("unexpected participant counts")
    if set(train.subjects) & set(test.subjects):
        raise ValueError("official train and test participants overlap")
    return train, test
