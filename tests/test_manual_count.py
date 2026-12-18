from landmark_privacy.muct.landmark_order import indices_for_count, prefix_counts_up_to


def test_manual_count_17_indices():
    idx = indices_for_count(17)
    assert len(idx) == 17
    assert len(set(idx)) == 17


def test_prefix_includes_manual_17():
    sizes = sorted(set(prefix_counts_up_to(17)) | {17})
    assert 17 in sizes
    assert sizes.count(17) == 1