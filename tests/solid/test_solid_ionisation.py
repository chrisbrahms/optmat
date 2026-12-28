# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: MIT
"""Prototype checks of the solid ionisation laws against independent limits."""

import numpy as np
import pytest
from scipy.constants import c, e, epsilon_0, hbar, m_e

from optmat.solid.ionisation import (
    KeldyshRate,
    SimpleAvalanche,
    circular_to_linear_ratio,
    keldysh_rate,
    solid_ionisation,
)


def test_reference_point():
    """SEP 5's silica point; 3.11e38 is from a separate earlier implementation."""
    field = np.sqrt(2 * 3.5e17 / (1.45 * epsilon_0 * c))
    rate = keldysh_rate(field, 800e-9, 9 * e, 0.64 * m_e)
    assert rate == pytest.approx(3.11e38, rel=5e-3)


def test_tunnelling_limit_is_kane():
    """As gamma falls the rate tends to Kane's, whose own correction is O(field)."""
    gap, mass = 9 * e, 0.64 * m_e
    field = np.sqrt(2 * 1e17 / (epsilon_0 * c))
    phase = (np.arange(20000) + 0.5) * np.pi / 40000
    force = e * field * np.cos(phase)
    kane = np.mean(
        force**2
        * np.sqrt(mass)
        / (18 * np.pi * hbar**2 * np.sqrt(gap))
        * np.exp(-np.pi * np.sqrt(mass) * gap**1.5 / (2 * hbar * force))
    )
    rates = [
        keldysh_rate(field, 40e-6 * k, gap, mass) for k in np.linspace(0.99, 1.01, 9)
    ]
    assert np.mean(rates) / kane == pytest.approx(1.105, abs=0.02)


def test_multiphoton_slope():
    """At low field the rate goes as the sixth power of intensity in silica."""
    rate = solid_ionisation("SiO2", 800e-9).photoionisation.rate
    assert np.log(rate(1.02e9) / rate(1e9)) / np.log(1.02**2) == pytest.approx(
        6, abs=0.15
    )


@pytest.mark.parametrize(
    ("intensity", "expected"), [(2e16, 0.15), (4e16, 0.09), (1e17, 0.24)]
)
def test_circular_ratio(intensity, expected):
    """Otobe's quartz ratios at 800 nm (vacuum intensity), as reproduced before."""
    field = np.sqrt(2 * intensity / (epsilon_0 * c))
    assert circular_to_linear_ratio(field, 800e-9, 9 * e, 0.3 * m_e) == pytest.approx(
        expected, rel=0.1
    )


def test_elliptical_refused():
    """There is no rate for elliptical light."""
    with pytest.raises(ValueError, match="only linear and circular"):
        KeldyshRate(800e-9, 9 * e, m_e, polarisation="elliptical")


def test_corrected_avalanche_is_weaker():
    """The common estimate exceeds the corrected one by at least 1.1 / ln 2."""
    old, new = (
        solid_ionisation("SiO2", 800e-9, avalanche=SimpleAvalanche(corrected=k))
        for k in (False, True)
    )
    assert old.simple_impact_rate(1e10) / new.simple_impact_rate(1e10) > 1.1 / np.log(2)
