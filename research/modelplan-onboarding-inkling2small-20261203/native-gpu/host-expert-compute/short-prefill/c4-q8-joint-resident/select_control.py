"""Pick the fastest quality-preserving policy that improved both direct crossover orders."""


def select_control(verified):
    arms = ('joint', 'joint_shortlist', 'joint_shortlist_decay')
    assert verified['quality']['joint']['measured_quality_preserved']
    guaranteed = {'joint': 0.0}
    for arm in arms[1:]:
        gains = verified['paired_late_gain_percent'][f'joint-to-{arm}']
        assert len(gains) == 2
        if verified['quality'][arm]['measured_quality_preserved'] and min(gains) > 0:
            guaranteed[arm] = min(gains)
    selected = max(guaranteed, key=guaranteed.get)
    return dict(arm=selected, shortlist=selected!='joint', decay=selected=='joint_shortlist_decay',
                minimum_paired_gain_percent=guaranteed[selected], source_sha256=verified['report_sha256'])
