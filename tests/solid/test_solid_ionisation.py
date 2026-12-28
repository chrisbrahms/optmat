# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: MIT
"""Prototype checks of the solid ionisation laws against independent limits."""

import numpy as np
import pytest
from scipy.constants import c, e, epsilon_0, hbar, m_e
from scipy.integrate import quad, solve_ivp

from optmat.solid.ionisation import (
    DynamicalAvalanche,
    KeldyshRate,
    MultiphotonRate,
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


@pytest.mark.parametrize(
    ("wavelength", "field", "expected"),
    [(800e-9, 5e10, 1.798), (1550e-9, 3e10, 1.525), (2000e-9, 2e10, 0.985)],
)
def test_circular_ratio_at_high_field(wavelength, field, expected):
    """Values converged separately with 8192 times and 256 angles."""
    ratio = circular_to_linear_ratio(field, wavelength, 9 * e, 0.3 * m_e)
    assert ratio == pytest.approx(expected, rel=5e-3)


def test_circular_ratio_does_not_collapse():
    """A fixed time grid gave 2e-4 here."""
    ratio = circular_to_linear_ratio(3e10, 2e-6, 9 * e, 0.3 * m_e)
    assert ratio == pytest.approx(1.625, rel=5e-3)


def test_circular_rate_is_linear_times_ratio():
    """The polarisation switch and the scale reach the rate."""
    linear = KeldyshRate(800e-9, 9 * e, 0.3 * m_e, 2.5)
    circular = KeldyshRate(800e-9, 9 * e, 0.3 * m_e, 2.5, "circular")
    ratio = circular_to_linear_ratio(1e10, 800e-9, 9 * e, 0.3 * m_e)
    assert circular.rate(1e10) / linear.rate(1e10) == pytest.approx(ratio)
    bare = keldysh_rate(1e10, 800e-9, 9 * e, 0.3 * m_e)
    assert linear.rate(1e10) == pytest.approx(2.5 * bare)


def test_calibration_point():
    """Silica's rate at 10 TW/cm^2 inside is Temnov 2006's (Table I)."""
    field = np.sqrt(2 * 1e17 / (1.453 * epsilon_0 * c))
    rate = solid_ionisation("SiO2", 800e-9).photoionisation.rate(field)
    assert rate == pytest.approx(7.5e37, rel=1e-6)


def test_heating_power_against_the_equation_of_motion():
    """The mean of force times velocity for m dv/dt = -eE - m v/tau."""
    laws, field = solid_ionisation("SiO2", 800e-9), 1e10
    omega, tau, mass = laws.omega, laws.collision_time, laws.drude_mass
    period = 2 * np.pi / omega

    def slopes(t, y):
        force = -e * field * np.cos(omega * t)
        return [force / mass - y[0] / tau, force * y[0]]

    ends = [40 * period, 50 * period]
    work = solve_ivp(
        slopes, (0, ends[1]), [0, 0], "DOP853", ends, rtol=1e-10, atol=[1e-6, 1e-32]
    ).y[1]
    power = (work[1] - work[0]) / (10 * period)
    assert laws.heating_power(field) == pytest.approx(power, rel=1e-6, abs=0)


def test_critical_energy():
    """The threshold ratio times the gap plus the cycle-averaged quiver energy."""
    laws, field = solid_ionisation("SiO2", 800e-9), 1e10
    phase = 2 * np.pi * np.arange(1000) / 1000
    momentum = e * field / laws.omega * np.sin(phase)
    quiver = np.mean(momentum**2) / (2 * laws.reduced_mass)
    expected = 1.1 * (9 * e + quiver)
    assert laws.critical_energy(field) == pytest.approx(expected, rel=1e-9, abs=0)


def test_dynamical_impact_rate_against_quadrature():
    """Collision rate at the mean energy times a Maxwellian's share above threshold."""
    law = DynamicalAvalanche()
    laws = solid_ionisation("SiO2", 800e-9, avalanche=law)
    mean = 6 * e
    lowest = float(laws.critical_energy(1e10)) / mean
    share = quad(
        lambda x: np.sqrt(27 / (2 * np.pi)) * np.sqrt(x) * np.exp(-1.5 * x),
        lowest,
        np.inf,
    )[0]
    speed = np.sqrt(2 * mean / laws.drude_mass)
    expected = law.cross_section * laws.density * speed * share
    assert laws.dynamical_impact_rate(mean, 1e10) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("field", [np.nan, np.inf, -1e9])
def test_bad_amplitudes_refused(field):
    """A failed field is not given a rate of zero."""
    with pytest.raises(ValueError, match="finite and non-negative"):
        keldysh_rate(field, 800e-9, 9 * e, m_e)


@pytest.mark.parametrize("name", ["wavelength", "gap", "reduced_mass", "scale"])
def test_bad_parameters_refused(name):
    """Every parameter must be positive."""
    values = {"wavelength": 800e-9, "gap": 9 * e, "reduced_mass": m_e, "scale": 1.0}
    with pytest.raises(ValueError, match=name):
        KeldyshRate(**{**values, name: -values[name]})


def test_avalanche_coefficient():
    """A stated coefficient gives coefficient times intensity, and no free energy."""
    law = SimpleAvalanche(coefficient=0.7e-4, index=1.8)
    laws = solid_ionisation("YAG", 1055e-9, avalanche=law)
    amplitude = np.sqrt(2 * 1e17 / (1.8 * epsilon_0 * c))
    assert float(laws.simple_impact_rate(amplitude)) == pytest.approx(
        7e12, rel=1e-12, abs=0
    )
    strong = SimpleAvalanche(coefficient=1e-2, index=1.8)
    with pytest.raises(ValueError, match="more energy than the heating"):
        solid_ionisation("YAG", 1055e-9, avalanche=strong).simple_impact_rate(amplitude)
    with pytest.raises(ValueError, match="go together"):
        SimpleAvalanche(coefficient=1e-4)
    with pytest.raises(ValueError, match="finite and positive"):
        SimpleAvalanche(coefficient=-1e-4, index=1.8)


def test_multiphoton_rate_loses_the_absorbed_power():
    """Each event takes the order times the photon energy out of the beam."""
    beta, intensity, index = 3.1e-65, 5e16, 1.82
    law = MultiphotonRate.from_absorption(800e-9, 5, beta, index)
    amplitude = np.sqrt(2 * intensity / (index * epsilon_0 * c))
    lost = float(law.rate(amplitude)) * 5 * hbar * 2 * np.pi * c / 800e-9
    assert lost == pytest.approx(beta * intensity**5, rel=1e-12)


def test_multiphoton_rate_of_silica():
    """Temnov 2006, Table I: 7.5e-47 s^-1 cm^9/W^6, so 7.5e37 at 1e17 W/m^2 inside."""
    law = solid_ionisation("SiO2", 800e-9, rate="multiphoton").photoionisation
    assert isinstance(law, MultiphotonRate)
    # cm^9/W^6 per volume: (1e-2 m)^9 per (1 W)^6.
    assert law.coefficient == pytest.approx(7.5e-47 * 1e-18, rel=1e-12, abs=0)
    amplitude = np.sqrt(2 * 1e17 / (1.453 * epsilon_0 * c))
    assert float(law.rate(amplitude)) == pytest.approx(7.5e37, rel=1e-9)
    assert float(law.rate(0.0)) == 0


def test_scaled_keldysh_meets_the_multiphoton_rate():
    """The two agree at the calibration point and part away from it."""
    amplitude = np.sqrt(2 * 1e17 / (1.82 * epsilon_0 * c))
    one, other = (
        solid_ionisation("YAG", 800e-9, rate=kind).photoionisation
        for kind in ("keldysh", "multiphoton")
    )
    assert one.rate(amplitude) == pytest.approx(other.rate(amplitude), rel=1e-9)
    assert other.rate(3 * amplitude) > 2 * one.rate(3 * amplitude)


def test_multiphoton_rate_refusals():
    """It belongs to one wavelength and polarisation, and takes whole photons."""
    with pytest.raises(ValueError, match="the rate is for"):
        solid_ionisation("YAG", 1055e-9, rate="multiphoton")
    with pytest.raises(ValueError, match="linear light"):
        solid_ionisation("YAG", 800e-9, rate="multiphoton", polarisation="circular")
    # The type checker of the test run refuses this before the class does.
    with pytest.raises((ValueError, TypeError)):
        MultiphotonRate(800e-9, 5.5, 1e-60, 1.8)
    with pytest.raises(ValueError, match="only linear and circular"):
        MultiphotonRate(800e-9, 5, 1e-60, 1.8, "elliptical")
    with pytest.raises(ValueError, match="coefficient must be"):
        MultiphotonRate(800e-9, 5, -1e-60, 1.8)
    with pytest.raises(ValueError, match="finite and non-negative"):
        MultiphotonRate(800e-9, 5, 1e-60, 1.8).rate(np.nan)
