"""Zero curve and Hull-White limits with known answers."""

import math

import numpy as np
import pytest

from pricing import curve, hull_white


def flat_curve(rate: float) -> curve.ZeroCurve:
    """Quotes implied by a flat continuously compounded zero rate, then bootstrapped."""
    deposits = {t: math.expm1(rate*t)/t for t in (.25, .5, 1.)}
    swaps = {float(n): (1 - math.exp(-rate*n))/sum(math.exp(-rate*i) for i in range(1, n + 1))
             for n in (2, 3, 5, 7, 10)}
    return curve.bootstrap(deposits, swaps)


def test_flat_curve_is_flat_between_pillars():
    zero_curve = flat_curve(.03)
    assert zero_curve.zero_rate(np.linspace(.1, 10., 100)) == pytest.approx(.03, abs=1e-14)
    with pytest.raises(ValueError):
        zero_curve.discount(10.5)
    with pytest.raises(ValueError):
        curve.payment_times(0., 2.3, 1)


def test_model_reproduces_the_curve_at_the_initial_state():
    model = hull_white.HullWhite(flat_curve(.03), mean_reversion=.05, volatility=.01)
    for maturity in (.5, 2., 7.5):
        assert model.bond(0., maturity, 0.) == pytest.approx(math.exp(-.03*maturity), rel=1e-14)


def test_vanishing_volatility_leaves_intrinsic_values():
    # With deterministic rates a caplet pays delta (F - K)^+ and a swaption its forward swap value
    zero_curve = flat_curve(.03)
    model = hull_white.HullWhite(zero_curve, mean_reversion=.05, volatility=1e-7)
    forward = 4*math.expm1(.03/4)
    payments = curve.payment_times(1., 5., 4)
    cap = hull_white.price(model, hull_white.Cap('cap', .02, 1., 5., 4))
    assert cap == pytest.approx((forward - .02)/4*zero_curve.discount(payments).sum(), rel=1e-6)
    assert hull_white.price(model, hull_white.Cap('floor', .02, 1., 5., 4)) < 1e-12
    swap_rate = curve.swap_rate(zero_curve, 2., 7., 1)
    annuity = zero_curve.discount(curve.payment_times(2., 7., 1)).sum()
    payer = hull_white.price(model, hull_white.Swaption('payer', swap_rate - .01, 2., 5., 1))
    assert payer == pytest.approx(.01*annuity, rel=1e-6)
