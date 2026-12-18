from landmark_privacy.muct.landmark_order import NESTED_LANDMARK_ORDER, indices_for_count


def test_nested_permutation_of_68():
    assert len(NESTED_LANDMARK_ORDER) == 68
    assert set(NESTED_LANDMARK_ORDER) == set(range(68))


def test_nested_prefix_property():
    a = indices_for_count(10)
    b = indices_for_count(15)
    assert a == b[:10]