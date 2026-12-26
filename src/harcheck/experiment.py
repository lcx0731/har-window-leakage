"""Every training participant takes a turn as the target and as the donor."""

from itertools import permutations

import numpy as np

from .dataset import DIGEST, URL, Panel
from .design import evaluate, matched_split, nearest, standardize

SEED = 20261226
METHODS = ("allowed", "purged", "unseen")


def paired_study(panel: Panel, seed=SEED):
    participants = np.unique(panel.subjects).tolist()
    totals = {p: {k: 0 for k in METHODS} for p in participants}
    comparisons = {name: {"wins": 0, "losses": 0, "ties": 0}
                   for name in ("allowed_vs_purged", "purged_vs_unseen")}
    n = pairs = exposed = picked = replaced = 0
    for target, donor in permutations(participants, 2):
        rng = np.random.default_rng([seed, target, donor])
        split = matched_split(panel, target, donor, rng)
        evaluation = evaluate(panel, split)
        pairs += 1
        n += len(split.probe)
        exposed += int(evaluation["allowed"]["available"].sum())
        picked += int(evaluation["allowed"]["selected"].sum())
        replaced += len(set(split.allowed) - set(split.purged))
        for name in METHODS:
            totals[target][name] += int(evaluation[name]["correct"].sum())
        for a, b in zip(METHODS, METHODS[1:]):
            one, two = evaluation[a]["correct"], evaluation[b]["correct"]
            record = comparisons[f"{a}_vs_{b}"]
            record["wins"] += int((one & ~two).sum())
            record["losses"] += int((~one & two).sum())
            record["ties"] += int((one == two).sum())

    per_target = n // len(participants)
    scores = [{k: row[k] / per_target for k in METHODS} for row in totals.values()]
    return {
        "seed": seed,
        "participants": len(participants),
        "pairs": pairs,
        "predictions_per_protocol": n,
        "decisions_per_target": per_target,
        "shared_half_pairs_in_training": sum(map(len, panel.neighbors)) // 2,
        "probes_with_shared_half_in_allowed": exposed,
        "nearest_with_shared_half_in_allowed": picked,
        "allowed_rows_replaced": replaced,
        "accuracy": {k: sum(r[k] for r in totals.values()) / n for k in METHODS},
        "paired_changes": comparisons,
        "target_accuracies_sorted_by_unseen": sorted(scores, key=lambda r: r["unseen"]),
    }


def official_score(train: Panel, test: Panel):
    """Use the complete training set for the separate UCI participant holdout."""
    if np.intersect1d(train.subjects, test.subjects).size:
        raise ValueError("participant overlap on the official holdout")
    n = len(train.labels)
    z = standardize(np.vstack((train.features, test.features)), np.arange(n))
    labels = train.labels[nearest(z[n:], z[:n])]
    good = labels == test.labels
    rates = [good[test.subjects == p].mean() for p in np.unique(test.subjects)]
    return {
        "train_windows": n, "test_windows": len(good),
        "test_participants": len(rates), "correct": int(good.sum()),
        "accuracy": float(good.mean()), "mean_participant_accuracy": float(np.mean(rates)),
        "activity_recall": [float(good[test.labels == label].mean()) for label in range(1, 7)],
    }


def study(train, test):
    return {
        "source": URL, "archive_sha256": DIGEST,
        "matched": paired_study(train),
        "official": official_score(train, test),
    }
