from landmark_privacy.experiment.splits import split_persons


def test_split_is_person_level_and_stable():
    people = [f"{i:03d}" for i in range(20)]
    s1 = split_persons(people, dev_fraction=0.3, random_seed=99)
    s2 = split_persons(people, dev_fraction=0.3, random_seed=99)
    assert s1.dev_persons == s2.dev_persons
    assert len(s1.dev_persons & s1.eval_persons) == 0
    assert len(s1.dev_persons) + len(s1.eval_persons) == 20