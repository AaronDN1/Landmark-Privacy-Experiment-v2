from landmark_privacy.muct.paths import parse_image_name


def test_parse_standard_name():
    p = parse_image_name("i200ta-mn")
    assert p.person_id == "200"
    assert p.camera == "a"
    assert p.lighting == "t"
    assert not p.is_mirror


def test_parse_mirror_name():
    p = parse_image_name("ir000qa-fn")
    assert p.is_mirror
    assert p.person_id == "000"