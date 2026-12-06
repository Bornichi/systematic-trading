"""Position-sizing guarantees for every sizing mode."""
import pytest

from conftest import CUT, make_prices

MODES = ["equal_weight", "vol_target", "ff_005", "ff_01", "ff_02"]
EPS = 1e-9


@pytest.mark.parametrize("mode", MODES)
def test_no_asset_exceeds_cap(build, mode):
    p = build(mode, max_weight=0.30)
    assert p.weights.max().max() <= 0.30 + EPS


@pytest.mark.parametrize("mode", ["equal_weight", "ff_01"])
@pytest.mark.parametrize("cap", [0.20, 0.45, 0.60])
def test_cap_is_configurable(build, mode, cap):
    p = build(mode, max_weight=cap)
    assert p.weights.max().max() <= cap + EPS


def test_pyramid_can_push_ff_past_old_cap_without_limit(build):
    """With no cap, the pyramid really does exceed 30% -- so the cap test above is meaningful."""
    p = build("ff_01", max_weight=None)
    assert p.weights.max().max() > 0.30


@pytest.mark.parametrize("mode", MODES)
def test_no_leverage_no_shorts(build, mode):
    p = build(mode)
    assert p.weights.sum(axis=1).max() <= 1.0 + EPS
    assert p.weights.min().min() >= -EPS


@pytest.mark.parametrize("bad", [0, -0.1, 1.5])
def test_invalid_cap_rejected(market, bad):
    import portfolio_corrected as pc
    with pytest.raises(ValueError):
        pc.SystemPortfolio(max_weight=bad)


@pytest.mark.parametrize("mode", ["equal_weight", "vol_target", "ff_01"])
def test_no_look_ahead(build, mode):
    """Changing every price after CUT must not change any weight or return before CUT."""
    a = build(mode, data=make_prices())
    b = build(mode, data=make_prices(scramble_after=CUT))
    assert (a.weights[:CUT] - b.weights[:CUT]).abs().max().max() < 1e-12
    assert (a.port_returns[:CUT] - b.port_returns[:CUT]).abs().max() < 1e-12
