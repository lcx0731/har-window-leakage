"""Build matched banks and fit the same standardized 1-nearest-neighbor rule."""

from dataclasses import dataclass

import numpy as np

from .dataset import Panel


@dataclass(frozen=True)
class Split:
    probe: np.ndarray
    common: np.ndarray
    allowed: np.ndarray
    purged: np.ndarray
    unseen: np.ndarray

    def banks(self):
        for name in ("allowed", "purged", "unseen"):
            yield name, np.sort(np.concatenate((self.common, getattr(self, name))))


def matched_split(panel: Panel, target, donor, rng, n_probe=6, n_extra=16) -> Split:
    """Reuse one random ordering per activity so purging replaces only affected rows."""
    if target == donor or target not in panel.subjects or donor not in panel.subjects:
        raise ValueError("choose two distinct participants in the panel")
    if any(type(n) is not int or n < 1 for n in (n_probe, n_extra)):
        raise ValueError("bank and probe sizes must be positive integers")
    common = np.flatnonzero((panel.subjects != target) & (panel.subjects != donor))
    if not common.size:
        raise ValueError("the comparison needs a third participant")
    probe, orders, replacements = [], [], []
    for label in np.unique(panel.labels):
        same = panel.labels == label
        order = rng.permutation(np.flatnonzero(same & (panel.subjects == target)))
        other = rng.permutation(np.flatnonzero(same & (panel.subjects == donor)))
        if len(order) < n_extra + n_probe or len(other) < n_extra:
            raise ValueError(f"insufficient windows for activity {label}")
        probe.extend(order[:n_probe])
        orders.append(order[n_probe:])
        replacements.extend(other[:n_extra])

    # Pool the exclusions across all labels, including any transition windows.
    blocked = set().union(*(panel.neighbors[i] for i in probe))
    allowed, purged = [], []
    for order in orders:
        allowed.extend(order[:n_extra])
        eligible = [i for i in order if i not in blocked]
        if len(eligible) < n_extra:
            raise ValueError("insufficient windows after removing shared blocks")
        purged.extend(eligible[:n_extra])
    return Split(np.asarray(probe), common, np.asarray(allowed), np.asarray(purged),
                 np.asarray(replacements))


def standardize(features, reference):
    """Use only the shared training rows to fix the metric for a matched comparison."""
    baseline = features[reference]
    mean, sd = baseline.mean(axis=0), baseline.std(axis=0)
    return (features - mean) / np.where(sd > 0, sd, 1)


def nearest(query, bank, batch_size=128):
    """Return column indices in a supplied bank. The first index wins exact ties."""
    if (query.ndim != 2 or bank.ndim != 2 or query.shape[1] != bank.shape[1]
            or not len(query) or not len(bank) or type(batch_size) is not int or batch_size < 1):
        raise ValueError("expected compatible nonempty matrices and a positive batch size")
    if not np.isfinite(query).all() or not np.isfinite(bank).all():
        raise ValueError("nearest neighbor requires finite features")
    norm = np.einsum("ij,ij->i", bank, bank)
    picks = []
    for start in range(0, len(query), batch_size):
        chunk = query[start:start + batch_size]
        # The omitted squared query norm is constant across the row.
        distance = norm[None, :] - 2 * (chunk @ bank.T)
        picks.append(np.argmin(distance, axis=1))
    return np.concatenate(picks)


def evaluate(panel: Panel, split: Split):
    """Measure both availability of a shared block and actual selection of its neighbor."""
    z = standardize(panel.features, split.common)
    truth = panel.labels[split.probe]
    results = {}
    for name, bank in split.banks():
        if np.intersect1d(bank, split.probe).size or np.unique(bank).size != bank.size:
            raise ValueError("training bank shares probe rows or contains duplicate rows")
        indices = bank[nearest(z[split.probe], z[bank])]
        members = set(bank)
        available = np.array([not panel.neighbors[i].isdisjoint(members) for i in split.probe])
        selected = np.array([j in panel.neighbors[i] for i, j in zip(split.probe, indices, strict=True)])
        if name != "allowed" and available.any():
            raise ValueError("unintended overlap with evaluation windows")
        results[name] = {
            "correct": panel.labels[indices] == truth,
            "available": available,
            "selected": selected,
        }
    return results
