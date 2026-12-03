import taverngym


def test_taverngym_constants_and_layout():
    layout = dict(taverngym.layout())
    assert taverngym.N_ACTIONS == 245
    assert taverngym.OBS_FLOATS == 3227
    assert taverngym.OBS_CARDS == 124
    assert taverngym.N_CARDS == 3984
    assert layout["OBS_FLOATS"] == 3227
    g = taverngym.Game(seed=1)
    assert g.num_players == 8
