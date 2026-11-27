import numpy as np
import pytest

from biattn_protonet.data.miniimagenet import (EXPECTED_NUM_CLASSES, IMAGES_PER_CLASS, SPLIT_CLASSES, SPLITS,
                                               check_split_class_lists, validate_split_data, verify_split_rows)
from biattn_protonet.data.sampler import (EpisodeSampler, generate_fixed_episodes, get_or_create_episodes,
                                          load_episodes)


def test_split_class_lists_are_disjoint_with_64_16_20_classes():
    check_split_class_lists()
    assert {s: len(SPLIT_CLASSES[s]) for s in SPLITS} == {"train": 64, "val": 16, "test": 20}
    tr, va, te = (set(SPLIT_CLASSES[s]) for s in SPLITS)
    assert len(tr | va | te) == 100
    assert not tr & va and not tr & te and not va & te


def test_verify_split_rows_accepts_reference_and_rejects_changes():
    rows = [(f"{c}{i:08d}.jpg", c) for c in SPLIT_CLASSES["val"] for i in range(IMAGES_PER_CLASS)]
    verify_split_rows("val", rows)
    with pytest.raises(ValueError):
        verify_split_rows("val", rows[:-1])  # one class with 599 images
    swapped = [(f, SPLIT_CLASSES["test"][0] if c == SPLIT_CLASSES["val"][0] else c) for f, c in rows]
    with pytest.raises(ValueError):
        verify_split_rows("val", swapped)


def test_synthetic_splits_have_reference_class_counts(synthetic_splits):
    for split in SPLITS:
        assert synthetic_splits[split].num_classes == EXPECTED_NUM_CLASSES[split]
        validate_split_data(split, synthetic_splits[split], per_class=25)


@pytest.mark.parametrize("n_way,k_shot,n_query", [(30, 1, 15), (20, 5, 15), (5, 5, 15)])
def test_support_and_query_are_disjoint(n_way, k_shot, n_query):
    labels = np.repeat(np.arange(64), 600)
    sampler = EpisodeSampler(labels, n_way, k_shot, n_query, seed=0)
    for _ in range(20):
        ep = sampler.sample()
        assert ep.support.shape == (n_way, k_shot) and ep.query.shape == (n_way, n_query)
        assert len(set(ep.classes)) == n_way
        assert not set(ep.support.ravel()) & set(ep.query.ravel())
        assert len(set(ep.query.ravel())) == n_way * n_query
        for i, c in enumerate(ep.classes):  # every image belongs to its episode class
            assert (labels[ep.support[i]] == c).all() and (labels[ep.query[i]] == c).all()


def test_sampler_state_roundtrip_reproduces_stream():
    labels = np.repeat(np.arange(10), 30)
    a = EpisodeSampler(labels, 5, 1, 3, seed=7)
    a.sample()
    state = a.state_dict()
    expected = a.sample()
    b = EpisodeSampler(labels, 5, 1, 3, seed=99)
    b.load_state_dict(state)
    got = b.sample()
    assert np.array_equal(expected.support, got.support) and np.array_equal(expected.query, got.query)


def test_fixed_episodes_are_deterministic_and_validated(tmp_path):
    labels = np.repeat(np.arange(20), 600)
    e1 = generate_fixed_episodes(labels, 5, 5, 15, 50, seed=1234)
    e2 = generate_fixed_episodes(labels, 5, 5, 15, 50, seed=1234)
    assert all(np.array_equal(a.query, b.query) for a, b in zip(e1, e2))
    path = str(tmp_path / "eps.npz")
    saved = get_or_create_episodes(path, labels, 5, 5, 15, 50, 1234)
    loaded, meta = load_episodes(path)
    assert meta["n_episodes"] == 50 and all(np.array_equal(a.support, b.support) for a, b in zip(saved, loaded))
    with pytest.raises(ValueError):
        get_or_create_episodes(path, labels, 5, 1, 15, 50, 1234)
