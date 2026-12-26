"""Small constructed arrays with known relationships. No download required."""

from itertools import combinations

import numpy as np
import pytest

from harcheck.dataset import Panel, features, load, shared_halves
from harcheck.design import evaluate, matched_split, nearest, standardize
from harcheck.experiment import official_score


def toy_panel():
    # Each recording is a chain of windows sharing exactly half their samples.
    signals = np.array([[[100 * g + j], [100 * g + j + 1]] for g in range(3) for j in range(24)])
    subjects = np.repeat([1, 2, 3], 24)
    labels = np.tile([1, 2], 36)  # adjacent windows intentionally have different labels
    return Panel(features(signals), labels, subjects, shared_halves(signals, subjects))


def test_shared_blocks_repeated_within_windows_and_across_people():
    a, b, c, d = [np.full((2, 2), i, dtype=float) for i in range(4)]
    signals = np.array([np.vstack(pair) for pair in [(a, b), (b, c), (d, b), (b, b), (a, b)]])
    found = shared_halves(signals, [1, 1, 1, 1, 2])
    assert found == ({1, 2, 3}, {0, 2, 3}, {0, 1, 3}, {0, 1, 2}, set())
    signals[1, 0, 1] += 0.00001
    assert not shared_halves(signals, [1, 1, 1, 1, 2])[1]


def test_block_index_agrees_with_pairwise_scan_after_row_shuffle():
    rng = np.random.default_rng(71)
    blocks = rng.integers(-2, 3, size=(30, 4, 3))
    x = np.concatenate((blocks[:-1], blocks[1:]), axis=1)[rng.permutation(29)]
    s = rng.integers(1, 3, size=len(x))
    links = shared_halves(x, s)
    for i, j in combinations(range(len(x)), 2):
        matches = any(np.array_equal(a, b) for a in np.split(x[i], 2) for b in np.split(x[j], 2))
        assert (i in links[j]) == (j in links[i]) == (s[i] == s[j] and matches)


def test_window_features_have_known_values_and_are_local():
    values = np.array([[[1, 4], [3, 2], [1, 2], [3, 4]], [[8, 9]] * 4])
    np.testing.assert_allclose(features(values)[0], [2, 3, 1, 1, 2, 4/3])
    np.testing.assert_array_equal(features(values[:1]), features(values)[:1])


def test_matching_preserves_rows_labels_and_all_eligible_windows():
    panel = toy_panel()
    for seed in range(12):
        split = matched_split(panel, 1, 2, np.random.default_rng(seed), 2, 4)
        blocked = set().union(*(panel.neighbors[i] for i in split.probe))
        assert set(panel.subjects[split.common]) == {3}
        assert set(panel.subjects[split.probe]) == {1}
        for name, rows in split.banks():
            assert set(rows).isdisjoint(split.probe)
            assert len(set(rows)) == 32
            assert np.bincount(panel.labels[rows]).tolist() == [0, 16, 16]
            assert set(panel.subjects[rows]) == ({2, 3} if name == "unseen" else {1, 3})
            if name != "allowed":
                assert set(rows).isdisjoint(blocked)
        assert set(split.allowed) - blocked <= set(split.purged)
        assert set(split.allowed) - set(split.purged) == set(split.allowed) & blocked
        results = evaluate(panel, split)
        assert not results["purged"]["available"].any()
        assert not results["unseen"]["available"].any()
        for values in results.values():
            assert np.all(~values["selected"] | values["available"])


def test_cross_label_overlap_is_blocked_even_when_all_candidates_are_neighbors():
    p = toy_panel()
    links = tuple(frozenset(np.flatnonzero((p.subjects == s) & (p.labels != y)))
                  for s, y in zip(p.subjects, p.labels))
    complete = Panel(p.features, p.labels, p.subjects, links)
    with pytest.raises(ValueError, match="after removing"):
        matched_split(complete, 1, 2, np.random.default_rng(0), 1, 1)


def test_held_out_extremes_never_change_reference_scaling():
    x = np.array([[1., 8.], [3., 8.], [100., 100.]])
    ref = np.array([0, 1])
    np.testing.assert_allclose(standardize(x, ref), [[-1, 0], [1, 0], [98, 92]])
    x[2] = 1e8
    np.testing.assert_allclose(standardize(x, ref)[:2], [[-1, 0], [1, 0]])


def test_blocked_distance_search_against_direct_distances_and_ties():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(81, 18))
    y = rng.normal(size=(13, 18))
    direct = np.argmin(np.linalg.norm(x[:, None, :] - y[None, :, :], axis=2), axis=1)
    for batch in (1, 12, 110):
        np.testing.assert_array_equal(nearest(x, y, batch), direct)
    assert nearest(np.array([[0.]]), np.array([[-1.], [1.]]))[0] == 0


def test_official_score_rejects_overlapping_subjects():
    with pytest.raises(ValueError, match="participant overlap"):
        official_score(toy_panel(), toy_panel())


def test_window_and_participant_accuracy_have_different_denominators():
    train = Panel(np.arange(6.).reshape(-1, 1), np.arange(1, 7), np.ones(6), ())
    test = Panel(np.array([[0.]] * 5 + [[5.]]), np.arange(1, 7), np.array([2] * 5 + [3]), ())
    results = official_score(train, test)
    assert results["accuracy"] == 2 / 6
    assert results["mean_participant_accuracy"] == pytest.approx(0.6)


@pytest.mark.parametrize("target, donor, n_probe, n_extra", [
    (1, 1, 1, 2), (5, 1, 1, 2), (1, 2, 0, 2), (1, 2, 2, 11),
])
def test_impossible_comparisons_fail(target, donor, n_probe, n_extra):
    with pytest.raises(ValueError):
        matched_split(toy_panel(), target, donor, np.random.default_rng(1), n_probe, n_extra)


def test_corrupt_download_rejected_before_reading_zip(tmp_path):
    archive = tmp_path / "corrupt.zip"
    archive.write_bytes(b"broken archive")
    with pytest.raises(ValueError, match="checksum"):
        load(archive)
