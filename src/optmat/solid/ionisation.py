# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: MIT

r"""Ionisation of solids: photoionisation rates and avalanche laws (PROTOTYPE).

Written by Claude as a prototype. The parameter sets below are typed in here, not
curated records, and are not in the review register: do not use them for results.

This module holds *local laws* only. A propagation code integrates the carrier density
along time; nothing here keeps a state.

**The field argument.** Every law takes ``amplitude``, the norm in V/m of the complex
envelope a of E(t) = Re[a exp(-i omega t)], that is sqrt(sum_i |a_i|^2). The
cycle-averaged intensity is n0 eps0 c amplitude^2 / 2 for every polarisation. For linear
light it is the peak field; for circular light the peak field is amplitude / sqrt(2).

**Rates are cycle-averaged**, per volume (m^-3 s^-1), both spins included.
"""

import functools
from dataclasses import dataclass, replace
from typing import Final, Literal, Protocol, runtime_checkable

import numpy as np
from numpy.typing import ArrayLike
from scipy.constants import c, e, epsilon_0, hbar, m_e
from scipy.special import dawsn, ellipe, ellipk, erfc, jv

__all__ = [
    "DynamicalAvalanche",
    "KeldyshRate",
    "MultiphotonRate",
    "NoAvalanche",
    "PhotoionisationRate",
    "Polarisation",
    "SimpleAvalanche",
    "SolidIonisation",
    "circular_to_linear_ratio",
    "keldysh_rate",
    "solid_ionisation",
]

type Polarisation = Literal["linear", "circular"]

_NO_RATE: Final = 1e7
"""Amplitude (V/m) at and below which circular light is given no ionisation."""


@runtime_checkable
class PhotoionisationRate(Protocol):
    """What a propagation code needs of a photoionisation rate.

    :class:`KeldyshRate` and :class:`MultiphotonRate` provide it; so may any other rate.
    """

    def rate(self, amplitude: ArrayLike) -> np.ndarray:
        """Return the cycle-averaged rate in m^-3 s^-1 at an amplitude in V/m."""
        ...


def _keldysh_scalar(field: float, omega: float, gap: float, mass: float) -> float:
    """Return the closed-form rate at one field; arguments in SI units."""
    gamma = omega * np.sqrt(mass * gap) / (e * field)
    # scipy's elliptic integrals take the parameter m = k^2.
    first, second = gamma**2 / (1 + gamma**2), 1 / (1 + gamma**2)
    k1, e1, k2, e2 = ellipk(first), ellipe(first), ellipk(second), ellipe(second)
    photons = 2 / np.pi * gap / (hbar * omega) * e2 / np.sqrt(first)
    lowest = np.floor(photons + 1)
    excess = lowest - photons
    decay = np.pi * (k1 - e1) / e2
    if lowest * decay > 700:  # below the smallest double
        return 0.0
    j = np.arange(int(60 / decay) + 50)
    channels = np.exp(-decay * j) * dawsn(
        np.sqrt(np.pi**2 * (excess + j) / (2 * k2 * e2))
    )
    return float(
        omega
        / (9 * np.pi)
        * (mass * omega / (hbar * np.sqrt(first))) ** 1.5
        * np.sqrt(np.pi / (2 * k2))
        * np.sum(channels)
        * np.exp(-decay * lowest)
    )


def keldysh_rate(
    amplitude: ArrayLike, wavelength: float, gap: float, reduced_mass: float
) -> np.ndarray:
    r"""Return Keldysh's rate for a solid in linear light, corrected.

    Two corrections to the printed formula (Keldysh 1965): the squared argument of
    Dawson's integral is pi^2 (nu + j) / (2 K2 E2) (Gruzdev 2014,
    doi:10.1117/1.OE.53.12.122515, Eq. 3), and the prefactor is omega/(9 pi), half of
    Keldysh's, so that the tunnelling limit is the cycle average of Kane 1959
    (doi:10.1016/0022-3697(60)90035-4, Eq. 39), which counts both spins.
    Gruzdev's printed prefactor is four times this one, 4 omega/(9 pi).

    Parameters
    ----------
    amplitude : array_like
        Field amplitude, V/m.
    wavelength : float
        Vacuum wavelength, m.
    gap : float
        Band gap, J.
    reduced_mass : float
        Electron-hole reduced mass, kg.

    Returns
    -------
    numpy.ndarray
        Rate, m^-3 s^-1.
    """
    field = np.asarray(amplitude, dtype=float)
    if not np.all(np.isfinite(field)) or np.any(field < 0):
        msg = "a field amplitude must be finite and non-negative"
        raise ValueError(msg)
    omega = 2 * np.pi * c / wavelength
    flat = [
        _keldysh_scalar(one, omega, gap, reduced_mass) if one > 0 else 0.0
        for one in field.ravel()
    ]
    return np.array(flat).reshape(field.shape)


def circular_to_linear_ratio(
    amplitude: float, wavelength: float, gap: float, reduced_mass: float
) -> float:
    """Return the circular rate over the linear one at equal intensity.

    The model of Otobe 2019 (doi:10.7566/JPSJ.88.024706, Eq. 15): parabolic bands and a
    constant coupling. Only the ratio is used, not that model's absolute rate.

    Parameters
    ----------
    amplitude : float
        Field amplitude (see the module docstring), V/m.
    wavelength : float
        Vacuum wavelength, m.
    gap : float
        Band gap, J.
    reduced_mass : float
        Reduced mass, kg.

    Returns
    -------
    float
        The ratio.
    """
    # Atomic units.
    hartree, field_au = 4.3597447222e-18, 5.14220675e11
    omega = hbar * 2 * np.pi * c / wavelength / hartree
    vector = amplitude / field_au / omega
    band, mass = gap / hartree, reduced_mass / m_e
    quiver = vector**2 / (4 * mass)
    linear = circular = 0.0
    order = int(np.floor((band + quiver) / omega)) + 1
    # The sums over angle and time must resolve the action, whose size grows as the
    # photon number: a fixed time grid aliases and the ratio collapses.
    cosines, weights = np.polynomial.legendre.leggauss(max(48, order // 2))
    for photon in range(order, 6 * order + 600):
        kinetic = photon * omega - band - quiver
        momentum = np.sqrt(2 * mass * kinetic)
        x = vector / np.sqrt(2) * momentum * np.sqrt(1 - cosines**2) / (mass * omega)
        add_circular = np.sqrt(kinetic) * np.sum(
            weights * (jv(photon - 1, x) ** 2 + jv(photon + 1, x) ** 2) / 4
        )
        fastest = photon + (momentum * vector / mass + vector**2 / (4 * mass)) / omega
        n_time = 2 ** int(np.ceil(np.log2(1.5 * fastest + 256)))
        phase = 2 * np.pi * np.arange(n_time) / n_time
        action = (
            momentum * cosines[:, None] * vector * np.sin(phase) / mass
            + vector**2 * np.sin(2 * phase) / (8 * mass)
        ) / omega
        moment = np.mean(np.cos(phase) * np.exp(1j * (action + photon * phase)), axis=1)
        add_linear = np.sqrt(kinetic) * np.sum(weights * np.abs(moment) ** 2)
        linear += add_linear
        circular += add_circular
        if photon > order + 2 and (
            add_linear < 1e-6 * linear and add_circular < 1e-6 * circular
        ):
            return float(circular / linear)
    msg = f"the circular ratio did not converge at {amplitude:.3g} V/m"
    raise RuntimeError(msg)


@dataclass(frozen=True)
class KeldyshRate:
    """The corrected Keldysh rate, times a visible calibration factor.

    Attributes
    ----------
    wavelength : float
        Vacuum wavelength, m.
    gap : float
        Band gap, J.
    reduced_mass : float
        Reduced mass, kg.
    scale : float
        Calibration against a measured rate; 1 for the bare formula.
    polarisation : {'linear', 'circular'}
        Circular light takes the linear rate times :func:`circular_to_linear_ratio`.
    """

    wavelength: float
    gap: float
    reduced_mass: float
    scale: float = 1.0
    polarisation: str = "linear"

    def __post_init__(self) -> None:
        """Refuse a polarisation without a rate."""
        if self.polarisation not in ("linear", "circular"):
            msg = (
                "only linear and circular light have a solid ionisation rate, "
                f"not {self.polarisation!r}"
            )
            raise ValueError(msg)
        for name in ("wavelength", "gap", "reduced_mass", "scale"):
            value = getattr(self, name)
            if not (np.isfinite(value) and value > 0):
                msg = f"{name} must be finite and positive, not {value!r}"
                raise ValueError(msg)

    def rate(self, amplitude: ArrayLike) -> np.ndarray:
        """Return the cycle-averaged rate in m^-3 s^-1 at an amplitude in V/m."""
        field = np.asarray(amplitude, dtype=float)
        bare = keldysh_rate(field, self.wavelength, self.gap, self.reduced_mass)
        if self.polarisation == "circular":
            ratio = [
                circular_to_linear_ratio(
                    one, self.wavelength, self.gap, self.reduced_mass
                )
                if one > _NO_RATE
                else 0.0
                for one in field.ravel()
            ]
            bare = bare * np.array(ratio).reshape(field.shape)
        return np.asarray(self.scale * bare)

    def calibrated(self, amplitude: float, measured: float) -> "KeldyshRate":
        """Return this rate scaled to a measured one (m^-3 s^-1) at one amplitude."""
        bare = float(replace(self, scale=1.0).rate(amplitude))
        return replace(self, scale=measured / bare)


@dataclass(frozen=True)
class MultiphotonRate:
    """A measured multiphoton rate, coefficient * I^order, I the intensity inside.

    It holds at the wavelength and polarisation of the measurement, and only while the
    order stays that of the lowest channel (Keldysh parameter well above one): at higher
    intensity it can exceed the full rate many times over. Nothing here scales it.

    Attributes
    ----------
    wavelength : float
        Vacuum wavelength of the measurement, m.
    order : int
        Number of photons.
    coefficient : float
        Rate per volume over I^order, m^-3 s^-1 (m^2/W)^order.
    index : float
        Refractive index that turns the amplitude into intensity.
    polarisation : {'linear', 'circular'}
        Polarisation of the measurement.
    """

    wavelength: float
    order: int
    coefficient: float
    index: float
    polarisation: str = "linear"

    def __post_init__(self) -> None:
        """Refuse an unusable number."""
        if self.polarisation not in ("linear", "circular"):
            msg = f"only linear and circular light, not {self.polarisation!r}"
            raise ValueError(msg)
        if isinstance(self.order, bool) or self.order != int(self.order):
            msg = f"the order is a whole number of photons, not {self.order!r}"
            raise ValueError(msg)
        for name in ("wavelength", "order", "coefficient", "index"):
            value = getattr(self, name)
            if not (np.isfinite(value) and value > 0):
                msg = f"{name} must be finite and positive, not {value!r}"
                raise ValueError(msg)

    @classmethod
    def from_absorption(
        cls,
        wavelength: float,
        order: int,
        absorption: float,
        index: float,
        polarisation: str = "linear",
    ) -> "MultiphotonRate":
        """Return the rate behind dI/dz = -absorption * I^order.

        The absorption is in m^(2 order - 3) / W^(order - 1). Each event takes
        ``order`` photons, so the rate is the absorbed power density over ``order``
        photon energies.
        """
        photon = hbar * 2 * np.pi * c / wavelength
        coefficient = absorption / (order * photon)
        return cls(wavelength, order, coefficient, index, polarisation)

    def rate(self, amplitude: ArrayLike) -> np.ndarray:
        """Return the cycle-averaged rate in m^-3 s^-1 at an amplitude in V/m."""
        field = np.asarray(amplitude, dtype=float)
        if not np.all(np.isfinite(field)) or np.any(field < 0):
            msg = "a field amplitude must be finite and non-negative"
            raise ValueError(msg)
        intensity = self.index * epsilon_0 * c * field**2 / 2
        # coefficient alone can be near the smallest double: the power goes first.
        root = self.coefficient ** (1 / self.order)
        return np.asarray((root * intensity) ** self.order)


@dataclass(frozen=True)
class NoAvalanche:
    """No impact ionisation. Carriers still absorb through the Drude current."""


@dataclass(frozen=True)
class SimpleAvalanche:
    """An impact rate proportional to the heating power, without a heating delay.

    The rate per electron is ``efficiency * P / energy``, P the heating power. The
    corrected form takes ln 2 and the critical energy, the long-pulse limit of the
    multiple rate equations for many photons (Rethfeld 2006,
    doi:10.1103/PhysRevB.73.035101). ``corrected=False`` is the common sigma I / gap,
    kept only to reproduce published simulations. ``saturates`` multiplies the rate by
    the share of units not yet ionised, which the propagation code applies.

    With ``coefficient`` the rate is that number times the intensity in the medium, as
    fits to damage thresholds state it (Xu 2007, doi:10.1016/j.optcom.2007.01.079, Eq.
    1); ``corrected`` and the heating then play no part. Such a number belongs to its
    own wavelength. The carriers' energy still comes from the Drude current, so a
    coefficient above sigma / gap would create energy; ``simple_impact_rate`` refuses
    one.

    Attributes
    ----------
    corrected : bool
        Take ln 2 and the critical energy, not the gap alone.
    saturates : bool
        Stop at full ionisation.
    coefficient : float or None
        Impact rate per electron over intensity, m^2/J (1 cm^2/J is 1e-4 m^2/J).
    index : float or None
        Refractive index that turns the amplitude into intensity; with ``coefficient``.
    """

    corrected: bool = True
    saturates: bool = True
    coefficient: float | None = None
    index: float | None = None

    def __post_init__(self) -> None:
        """Refuse a coefficient without an index, or a non-positive number."""
        if (self.coefficient is None) != (self.index is None):
            msg = "an avalanche coefficient and its refractive index go together"
            raise ValueError(msg)
        for value in (self.coefficient, self.index):
            if value is not None and not (np.isfinite(value) and value > 0):
                msg = (
                    f"coefficient and index must be finite and positive, not {value!r}"
                )
                raise ValueError(msg)


@dataclass(frozen=True)
class DynamicalAvalanche:
    """Dynamical rate equations: the electrons' mean energy is followed too.

    Deziel et al. 2021 (doi:10.1103/PhysRevB.104.045201, Eqs. 6-10).

    Attributes
    ----------
    cross_section : float
        Impact cross-section, m^2 (their Table I: 0.661e-19 in silica).
    """

    cross_section: float = 0.661e-19


@dataclass(frozen=True)
class SolidIonisation:
    """Everything local a propagation code needs to ionise one solid.

    Attributes
    ----------
    material : str
        Name.
    photoionisation : PhotoionisationRate
        The rate.
    wavelength : float
        Vacuum wavelength at which the heating is evaluated, m.
    gap : float
        Energy paid per photoionisation, J.
    reduced_mass : float
        Reduced mass, kg; sets the quiver energy added to the gap.
    drude_mass : float
        Transport mass, kg.
    collision_time : float
        Momentum relaxation time, s.
    density : float
        Density of ionisable units, m^-3.
    trapping_time : float
        Time in which free carriers are removed, s; ``inf`` for none.
    threshold_ratio : float
        Impact threshold over (gap + quiver energy): 1.5 for equal masses, about 1.1
        for heavy holes.
    avalanche : NoAvalanche or SimpleAvalanche or DynamicalAvalanche
        The avalanche law.
    """

    material: str
    photoionisation: PhotoionisationRate
    wavelength: float
    gap: float
    reduced_mass: float
    drude_mass: float
    collision_time: float
    density: float
    trapping_time: float = np.inf
    threshold_ratio: float = 1.5
    avalanche: NoAvalanche | SimpleAvalanche | DynamicalAvalanche = NoAvalanche()

    def __post_init__(self) -> None:
        """Refuse a rate that belongs to another wavelength."""
        at = getattr(self.photoionisation, "wavelength", self.wavelength)
        if not np.isclose(at, self.wavelength, rtol=1e-3, atol=0):
            msg = f"the rate is for {at:.4g} m, not {self.wavelength:.4g} m"
            raise ValueError(msg)

    @property
    def omega(self) -> float:
        """Angular frequency, rad/s."""
        return 2 * np.pi * c / self.wavelength

    def heating_power(self, amplitude: ArrayLike) -> np.ndarray:
        """Return the cycle-averaged Drude power per electron, W.

        Equal to sigma_D I, and needs no refractive index.
        """
        field, tau = np.asarray(amplitude, dtype=float), self.collision_time
        return np.asarray(
            (e * field) ** 2
            * tau
            / (2 * self.drude_mass * (1 + (self.omega * tau) ** 2))
        )

    def critical_energy(self, amplitude: ArrayLike) -> np.ndarray:
        """Return the kinetic energy an electron needs for an impact, J."""
        field = np.asarray(amplitude, dtype=float)
        quiver = (e * field) ** 2 / (4 * self.reduced_mass * self.omega**2)
        return np.asarray(self.threshold_ratio * (self.gap + quiver))

    def simple_impact_rate(self, amplitude: ArrayLike) -> np.ndarray:
        """Return the simple avalanche's impact rate per electron, s^-1."""
        if not isinstance(self.avalanche, SimpleAvalanche):
            msg = "the material has no simple avalanche"
            raise TypeError(msg)
        power = self.heating_power(amplitude)
        law = self.avalanche
        if law.coefficient is not None and law.index is not None:
            per_square = law.coefficient * law.index * epsilon_0 * c / 2
            if per_square * self.gap > float(self.heating_power(1.0)):
                msg = (
                    "the avalanche coefficient takes more energy than the heating gives"
                )
                raise ValueError(msg)
            return np.asarray(per_square * np.asarray(amplitude, dtype=float) ** 2)
        if law.corrected:
            return np.asarray(np.log(2) * power / self.critical_energy(amplitude))
        return np.asarray(power / self.gap)

    def dynamical_impact_rate(
        self, mean_energy: ArrayLike, amplitude: ArrayLike
    ) -> np.ndarray:
        """Return the impact rate per electron at a mean kinetic energy in J, s^-1.

        The share of a Maxwellian above the critical energy, times the collision rate
        with every unit whole: the propagation code multiplies by the share of units not
        yet ionised (Deziel's Eq. 10 takes their density).
        """
        if not isinstance(self.avalanche, DynamicalAvalanche):
            msg = "the material has no dynamical avalanche"
            raise TypeError(msg)
        energy = np.maximum(np.asarray(mean_energy, dtype=float), 1e-30)
        r = np.sqrt(1.5 * self.critical_energy(amplitude) / energy)
        share = erfc(r) + 2 * r / np.sqrt(np.pi) * np.exp(-(r**2))
        speed = np.sqrt(2 * energy / self.drude_mass)
        return np.asarray(self.avalanche.cross_section * self.density * speed * share)


@dataclass(frozen=True)
class _Set:
    """One provisional parameter set; energies in eV, masses in m_e, times in s."""

    gap: float
    reduced_mass: float
    drude_mass: float
    collision_time: float
    density: float
    trapping_time: float
    threshold_ratio: float
    index: float
    calibration: tuple[float, float, float]
    """Wavelength (m), internal intensity (W/m^2) and rate (m^-3 s^-1) measured."""
    order: int
    """Number of photons of the measured rate."""


_SETS: Final = {
    # Calibration: Temnov 2006, doi:10.1103/PhysRevLett.97.237403, Table I, good to a
    # factor of 3; whether its intensity is inside the sample is not stated. Sapphire's
    # point sits just past a channel closing of this model: its scale (about 300) makes
    # the rate up to 5 times too high just below it. Refit over a range before use.
    "SiO2": _Set(9.0, 0.3, 1.0, 1e-15, 2.2e28, 150e-15, 1.1, 1.453,
                 (800e-9, 1e17, 7.5e37), 6),
    "Al2O3": _Set(9.9, 0.3, 1.0, 1.2e-15, 2.35e28, np.inf, 1.5, 1.76,
                  (800e-9, 1e17, 2.0e38), 6),
    # YAG: no sourced plasma set exists; gap, mass and time are judgements. Calibration:
    # five-photon coefficient 3.1e-65 m^7/W^4 (Okhrimchuk 2009,
    # doi:10.1134/S1054660X09070081), possibly too high.
    "YAG": _Set(7.7, 0.6, 1.0, 1e-15, 4.63e27, np.inf, 1.5, 1.82,
                (800e-9, 1e17, 3.1e20 / (5 * hbar * 2 * np.pi * c / 800e-9)), 5),
}  # fmt: skip


@functools.cache
def solid_ionisation(
    material: str,
    wavelength: float,
    *,
    avalanche: NoAvalanche | SimpleAvalanche | DynamicalAvalanche | None = None,
    polarisation: str = "linear",
    calibrated: bool = True,
    rate: Literal["keldysh", "multiphoton"] = "keldysh",
) -> SolidIonisation:
    """Return a provisional parameter set for ``"SiO2"``, ``"Al2O3"`` or ``"YAG"``.

    Parameters
    ----------
    material : str
        The material.
    wavelength : float
        Vacuum wavelength, m.
    avalanche : object, optional
        The avalanche law; none by default.
    polarisation : {'linear', 'circular'}, optional
        Polarisation of the light.
    calibrated : bool, optional
        Scale the Keldysh rate to the measured one at the set's calibration point.
    rate : {'keldysh', 'multiphoton'}, optional
        The measured power law itself with ``"multiphoton"``: linear light, and only at
        the wavelength of the measurement.

    Returns
    -------
    SolidIonisation
        The laws.
    """
    one = _SETS[material]
    gap, mass = one.gap * e, one.reduced_mass * m_e
    at, intensity, measured = one.calibration
    law: PhotoionisationRate
    if rate == "multiphoton":
        if polarisation != "linear":
            msg = "the measured coefficients are for linear light"
            raise ValueError(msg)
        coefficient = measured / intensity**one.order
        law = MultiphotonRate(at, one.order, coefficient, one.index)
    elif rate == "keldysh":
        law = KeldyshRate(wavelength, gap, mass, 1.0, polarisation)
    else:
        msg = f"rate must be 'keldysh' or 'multiphoton', not {rate!r}"
        raise ValueError(msg)
    if calibrated and isinstance(law, KeldyshRate):
        field = np.sqrt(2 * intensity / (one.index * epsilon_0 * c))
        scale = KeldyshRate(at, gap, mass).calibrated(field, measured).scale
        law = replace(law, scale=scale)
    return SolidIonisation(
        material,
        law,
        wavelength,
        gap,
        mass,
        one.drude_mass * m_e,
        one.collision_time,
        one.density,
        one.trapping_time,
        one.threshold_ratio,
        NoAvalanche() if avalanche is None else avalanche,
    )
