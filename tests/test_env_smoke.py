import json

import taverngym


def test_taverngym_constants_and_layout():
    layout = dict(taverngym.layout())
    catalog = json.loads(taverngym.catalog_json())
    assert taverngym.N_ACTIONS == 245
    assert taverngym.OBS_FLOATS == 3227
    assert taverngym.OBS_CARDS == 124
    # Patch 37.0.2 has 3984 card slots (index 0 = empty + 3983 catalog cards);
    # Patch 37.2 adds new cards while preserving the exact observation/action layout.
    assert taverngym.N_CARDS >= 3984
    assert taverngym.N_CARDS == len(catalog) + 1
    assert layout["OBS_FLOATS"] == 3227
    g = taverngym.Game(seed=1)
    assert g.num_players == 8
