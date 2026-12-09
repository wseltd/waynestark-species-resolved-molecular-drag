"""Shared parallel-rectangle free-molecular cavity force solver (V3-pair, V2, legacy V1).

Exposes the corrected Paper III parallel-cavity kinetic calculation (``v3_pair_kinetic``),
the continuous collimated exposed-area baseline (``v2_collimated_area``), and the explicit
legacy centroid-ray reproduction mode (``v1_legacy_centroid``) through one shared
implementation consumed by Python callers, the CLI (``thermosphere-consequence cavity-force``),
and the HTTP API (``POST /cavity-force``).

Supported geometry family
-------------------------
Centred parallel rectangular bus-plus-array configuration in the spacecraft body frame:
  * Cuboid bus centred at the origin: ``[-L_x/2, L_x/2] x [-W_b/2, W_b/2] x [-H_b/2, H_b/2]``.
  * Zero-thickness planar solar array parallel to the bus top face at
    ``z_arr = H_b/2 + gap_m`` spanning ``[-L_x/2, L_x/2] x [-W_a/2, W_a/2]``.
  * Constraints: ``L_x > 0``, ``W_a >= W_b > 0``, ``H_b > 0``, ``gap_m > 0``.

Supported attitude, flow and gas-surface assumptions
----------------------------------------------------
  * Free-molecular single-impact regime (Knudsen number ``Kn >> 1``).
  * Incoming shifted Maxwellian velocity distribution per species with zero sideslip
    in the body x-z pitch plane: spacecraft relative velocity unit vector
    ``u_sc = (cos(theta), 0, sin(theta))``, incoming mean flow ``u_flow = -u_sc``,
    ``theta in [0, 180] deg``.
  * Diffuse Sentman gas-surface re-emission (``sentman_diffuse``) with caller-supplied
    energy accommodation ``alpha in [0, 1]`` and wall temperature ``T_w > 0``.
  * Multi-reflection particle trapping (DSMC) and exterior 3D bus-sidewall overhang
    (``V3-full``) are outside this parallel-pair solver and are explicitly noted in output
    metadata.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any, Literal

import numpy as np
from scipy.integrate import quad

from .. import __version__
from ..domain.constants import K_B
from ..domain.species import ALL_SPECIES, UnknownSpeciesError, species_mass
from .geometry import self_shadowing_visibility
from .proxy_geometry import bus_with_array_proxy

__all__ = [
    "CavityAtmosphereState",
    "CavityMethod",
    "ExactParallelCavityQuadrature",
    "ParallelCavityForceResult",
    "ParallelCavityGeometry",
    "SUPPORTED_METHODS",
    "SUPPORTED_SURFACE_MODELS",
    "SUPPORTED_VELOCITY_CONVENTIONS",
    "UnsupportedInputError",
    "compute_parallel_cavity_forces",
    "evaluate_parallel_cavity_request",
    "starlink_like_cavity",
    "starlink_reference_atmosphere",
]

CavityMethod = Literal["v3_pair_kinetic", "v2_collimated_area", "v1_legacy_centroid"]
SUPPORTED_METHODS: tuple[str, ...] = (
    "v3_pair_kinetic",
    "v2_collimated_area",
    "v1_legacy_centroid",
)
SUPPORTED_SURFACE_MODELS: tuple[str, ...] = ("sentman_diffuse",)
SUPPORTED_VELOCITY_CONVENTIONS: tuple[str, ...] = ("spacecraft_relative_to_atmosphere",)

_SQRT_PI = math.sqrt(math.pi)
_KB = float(K_B.value)
_SIGMA_REF_M2 = math.pi * (3.64e-10 ** 2)  # N2 kinetic cross-section for Kn diagnostic


class UnsupportedInputError(ValueError):
    """Raised when a geometry, flow, attitude, species, or surface request falls outside implemented scope."""

    def __init__(self, reason: str, *, field: str | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.field = field

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": "unsupported_input",
            "field": self.field,
            "reason": self.reason,
            "supported_capability": {
                "geometry_family": (
                    "centred parallel rectangles: bus_length_m > 0, array_width_m >= bus_width_m > 0, "
                    "bus_height_m > 0, gap_m > 0 (common x-length L_x shared by bus and array)"
                ),
                "methods": list(SUPPORTED_METHODS),
                "surface_models": list(SUPPORTED_SURFACE_MODELS),
                "pitch_deg_range": [0.0, 180.0],
                "sideslip_deg": 0.0,
                "velocity_conventions": list(SUPPORTED_VELOCITY_CONVENTIONS),
                "species": sorted(ALL_SPECIES.keys()),
            },
            "provenance": {
                "package_name": "waynestark-species-resolved-molecular-drag",
                "package_version": __version__,
                "module": __name__,
            },
        }


def _require_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise UnsupportedInputError(f"{name} must be a finite real number, got {value!r}", field=name)
    val = float(value)
    if not math.isfinite(val):
        raise UnsupportedInputError(f"{name} must be finite, got {value!r}", field=name)
    return val


@dataclass(frozen=True, slots=True)
class ParallelCavityGeometry:
    """Centred parallel-rectangle bus-plus-array geometry family."""

    bus_length_m: float
    bus_width_m: float
    bus_height_m: float
    array_width_m: float
    gap_m: float
    mass_kg: float | None = None
    name: str = "parallel_cavity_geometry"

    def __post_init__(self) -> None:
        lx = _require_finite_float(self.bus_length_m, "bus_length_m")
        wb = _require_finite_float(self.bus_width_m, "bus_width_m")
        hb = _require_finite_float(self.bus_height_m, "bus_height_m")
        wa = _require_finite_float(self.array_width_m, "array_width_m")
        gap = _require_finite_float(self.gap_m, "gap_m")
        if lx <= 0.0:
            raise UnsupportedInputError(f"bus_length_m must be > 0, got {lx}", field="bus_length_m")
        if wb <= 0.0:
            raise UnsupportedInputError(f"bus_width_m must be > 0, got {wb}", field="bus_width_m")
        if hb <= 0.0:
            raise UnsupportedInputError(f"bus_height_m must be > 0, got {hb}", field="bus_height_m")
        if wa <= 0.0:
            raise UnsupportedInputError(f"array_width_m must be > 0, got {wa}", field="array_width_m")
        if wa < wb:
            raise UnsupportedInputError(
                f"array_width_m ({wa}) must be >= bus_width_m ({wb}) for the implemented parallel-cavity derivation",
                field="array_width_m",
            )
        if gap <= 0.0:
            raise UnsupportedInputError(f"gap_m must be > 0, got {gap}", field="gap_m")
        if self.mass_kg is not None:
            m = _require_finite_float(self.mass_kg, "mass_kg")
            if m <= 0.0:
                raise UnsupportedInputError(f"mass_kg must be > 0 when supplied, got {m}", field="mass_kg")

    @property
    def array_offset_z_m(self) -> float:
        """Height of the planar solar array above the bus centre plane z=0 [m]."""
        return 0.5 * self.bus_height_m + self.gap_m

    @property
    def bus_top_z_m(self) -> float:
        return 0.5 * self.bus_height_m

    @property
    def bus_top_area_m2(self) -> float:
        return self.bus_length_m * self.bus_width_m

    @property
    def array_area_m2(self) -> float:
        return self.bus_length_m * self.array_width_m

    @property
    def reference_area_m2(self) -> float:
        return self.bus_top_area_m2 + self.array_area_m2

    @property
    def bus_to_array_width_ratio(self) -> float:
        return self.bus_width_m / self.array_width_m

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "family": "centred_parallel_rectangles",
            "units": {"lengths": "m", "areas": "m^2", "mass": "kg"},
            "bus_length_m": self.bus_length_m,
            "bus_width_m": self.bus_width_m,
            "bus_height_m": self.bus_height_m,
            "array_length_m": self.bus_length_m,
            "array_width_m": self.array_width_m,
            "gap_m": self.gap_m,
            "bus_top_z_m": self.bus_top_z_m,
            "array_z_m": self.array_offset_z_m,
            "bus_top_area_m2": self.bus_top_area_m2,
            "array_area_m2": self.array_area_m2,
            "reference_area_m2": self.reference_area_m2,
            "bus_to_array_width_ratio": self.bus_to_array_width_ratio,
            "aspect_length_over_gap": self.bus_length_m / self.gap_m,
            "aspect_bus_width_over_gap": self.bus_width_m / self.gap_m,
            "mass_kg": self.mass_kg,
        }


@dataclass(frozen=True, slots=True)
class CavityAtmosphereState:
    """Caller-supplied local neutral atmospheric state (zero external atmosphere-model dependency)."""

    number_densities_m3: Mapping[str, float]
    temperature_k: float
    relative_speed_m_s: float
    velocity_convention: str = "spacecraft_relative_to_atmosphere"
    state_label: str = "caller_supplied_state"

    def __post_init__(self) -> None:
        if not isinstance(self.number_densities_m3, Mapping) or not self.number_densities_m3:
            raise UnsupportedInputError(
                "number_densities_m3 must be a non-empty mapping of species symbol to number density [m^-3]",
                field="number_densities_m3",
            )
        t_k = _require_finite_float(self.temperature_k, "temperature_k")
        if t_k <= 0.0:
            raise UnsupportedInputError(f"temperature_k must be > 0 K, got {t_k}", field="temperature_k")
        v_rel = _require_finite_float(self.relative_speed_m_s, "relative_speed_m_s")
        if v_rel <= 0.0:
            raise UnsupportedInputError(
                f"relative_speed_m_s must be > 0 m/s, got {v_rel}", field="relative_speed_m_s"
            )
        if self.velocity_convention not in SUPPORTED_VELOCITY_CONVENTIONS:
            raise UnsupportedInputError(
                f"unsupported velocity_convention {self.velocity_convention!r}; expected one of {SUPPORTED_VELOCITY_CONVENTIONS}",
                field="velocity_convention",
            )
        total_nd = 0.0
        for sym, nd in self.number_densities_m3.items():
            try:
                species_mass(sym)
            except UnknownSpeciesError as exc:
                raise UnsupportedInputError(str(exc), field="number_densities_m3") from exc
            nd_f = _require_finite_float(nd, f"number_densities_m3[{sym!r}]")
            if nd_f < 0.0:
                raise UnsupportedInputError(
                    f"number_densities_m3[{sym!r}] must be >= 0 m^-3, got {nd_f}",
                    field="number_densities_m3",
                )
            total_nd += nd_f
        if total_nd <= 0.0:
            raise UnsupportedInputError(
                "at least one species must have strictly positive number density (> 0 m^-3)",
                field="number_densities_m3",
            )


def starlink_like_cavity(*, mass_kg: float | None = 297.0) -> ParallelCavityGeometry:
    """Return the exact Paper III Starlink-like public-data proxy cavity dimensions."""
    return ParallelCavityGeometry(
        bus_length_m=2.8,
        bus_width_m=1.4,
        bus_height_m=0.2,
        array_width_m=8.0,
        gap_m=0.9,
        mass_kg=mass_kg,
        name="starlink_like_proxy",
    )


def starlink_reference_atmosphere() -> CavityAtmosphereState:
    """Return Paper III's archived 2022-02-04 14:00 UTC 210 km NRLMSIS 2.1 reference state."""
    return CavityAtmosphereState(
        number_densities_m3={
            "Ar": 1649613815657.9124,
            "H": 114979591544.21902,
            "He": 12848160732987.205,
            "N": 38442341005669.93,
            "N2": 2185059923648305.8,
            "NO": 1799215426896.2913,
            "O": 3092304418691939.0,
            "O2": 175424340513013.34,
            "anomalous_O": 0.03261017960624655,
        },
        temperature_k=923.9803476408316,
        relative_speed_m_s=7495.2345988594825,
        velocity_convention="spacecraft_relative_to_atmosphere",
        state_label="paper3_reference_2022-02-04T14:00:00Z_210km_lat53.22_lon0_nrlmsis21",
    )


def _sentman_cd_cl(s: float, mu: float, alpha: float, tw: float, tinf: float) -> tuple[float, float]:
    """Closed-form Sentman diffuse drag and lift coefficients for one flat plate at cosine incidence mu."""
    ell = math.sqrt(max(0.0, 1.0 - mu * mu))
    p = math.exp(-((mu * s) ** 2)) / s
    g = 0.5 / (s * s)
    z = math.erfc(-mu * s)
    r = math.sqrt(max(0.0, 0.5 * (1.0 - alpha) + alpha * tw / (tinf * s * s)))
    cd = p / _SQRT_PI + mu * (1.0 + g) * z + 0.5 * mu * r * (mu * _SQRT_PI * z + p)
    cl = (ell * g * z + 0.5 * ell * r * (mu * _SQRT_PI * z + p)) if ell > 1e-12 else 0.0
    return cd, cl


def _trunc_gauss_moments(lo: float, hi: float, h: float) -> tuple[float, float, float]:
    """Exact 0th, 1st, 2nd moments of pi^(-1/2) * exp(-(x - h)^2) on [lo, hi], erfc-safe."""
    a = lo - h
    b = hi - h
    if a >= 0.0:
        z = 0.5 * (math.erfc(a) - math.erfc(b))
    elif b <= 0.0:
        z = 0.5 * (math.erfc(-b) - math.erfc(-a))
    else:
        z = 0.5 * (math.erf(b) - math.erf(a))
    ea = math.exp(-(a * a)) if abs(a) < 27.0 else 0.0
    eb = math.exp(-(b * b)) if abs(b) < 27.0 else 0.0
    m1 = h * z + (ea - eb) / (2.0 * _SQRT_PI)
    m2 = (h * h + 0.5) * z + ((lo + h) * ea - (hi + h) * eb) / (2.0 * _SQRT_PI)
    return z, m1, m2


def _cavity_horizontal_expectations(
    u: float,
    h: float,
    *,
    bus_length_m: float,
    bus_width_m: float,
    array_width_m: float,
    gap_m: float,
) -> tuple[float, float]:
    """Exact closed-form horizontal Gaussian expectations E[phi_x * phi_y] and E[c_x * phi_x * phi_y]
    for centred parallel rectangles (L_x, W_b, W_a >= W_b, gap_m > 0) at normal speed u > 0 and drift h.
    """
    a = (bus_length_m / gap_m) * u
    if a <= 1e-13:
        return 0.0, 0.0
    b = (0.5 * (array_width_m - bus_width_m) / gap_m) * u
    c = (0.5 * (array_width_m + bus_width_m) / gap_m) * u
    z_l, m1_l, m2_l = _trunc_gauss_moments(-a, 0.0, h)
    z_r, m1_r, m2_r = _trunc_gauss_moments(0.0, a, h)
    ex = z_l + z_r + (m1_l - m1_r) / a
    exx = m1_l + m1_r + (m2_l - m2_r) / a
    if b >= 26.0:
        ey = 1.0
    else:
        ec = math.exp(-(c * c)) if c < 27.0 else 0.0
        eb = math.exp(-(b * b)) if b < 27.0 else 0.0
        erfc_diff = math.erfc(b) - math.erfc(c)
        ey = math.erf(b) + (c * erfc_diff + (ec - eb) / _SQRT_PI) / (c - b)
    return ex * ey, exx * ey


class ExactParallelCavityQuadrature:
    """Analytic horizontal Gaussian moments + adaptive mean-centred 1D normal quadrature (`V3-pair`)."""

    def __init__(
        self,
        geometry: ParallelCavityGeometry,
        *,
        epsabs: float = 1e-13,
        epsrel: float = 1e-12,
        limit: int = 200,
    ) -> None:
        self.geometry = geometry
        self.epsabs = _require_finite_float(epsabs, "quad_epsabs")
        self.epsrel = _require_finite_float(epsrel, "quad_epsrel")
        if self.epsabs <= 0.0 or self.epsrel <= 0.0:
            raise UnsupportedInputError("quad_epsabs and quad_epsrel must be strictly positive")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 10:
            raise UnsupportedInputError(f"quad_limit must be an integer >= 10, got {limit!r}", field="quad_limit")
        self.limit = limit

    def incoming_moments(
        self, s: float, pitch_deg: float
    ) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        """Return ((gamma_b, p_in_b, fx_in_b), (gamma_a, p_in_a, fx_in_a)) depending only on (geometry, s, pitch_deg)."""
        rad = math.radians(pitch_deg)
        ca, sa = math.cos(rad), math.sin(rad)
        h = -s * ca
        inv_s = 1.0 / s
        inv_s2 = inv_s * inv_s
        g = self.geometry
        ratio_a = g.bus_to_array_width_ratio
        out: list[tuple[float, float, float]] = []
        for face_sign, ratio in ((1.0, 1.0), (-1.0, ratio_a)):
            mean = face_sign * s * sa
            upper = max(14.0, mean + 12.0)
            pts = sorted(
                {0.0, upper}
                | {x for x in (mean - 6.0, mean - 2.0, mean, mean + 2.0, mean + 6.0) if 0.0 < x < upper}
            )
            if mean < -18.0:
                out.append((0.0, 0.0, 0.0))
                continue

            def _int_one(kind: int) -> float:
                def integrand(u: float) -> float:
                    du = u - mean
                    if du * du > 700.0:
                        return 0.0
                    dens = math.exp(-(du * du)) / _SQRT_PI
                    blk, bmom = _cavity_horizontal_expectations(
                        u,
                        h,
                        bus_length_m=g.bus_length_m,
                        bus_width_m=g.bus_width_m,
                        array_width_m=g.array_width_m,
                        gap_m=g.gap_m,
                    )
                    if kind == 0:
                        return (u * inv_s) * dens * (1.0 - ratio * blk)
                    if kind == 1:
                        return (2.0 * u * u * inv_s2) * dens * (1.0 - ratio * blk)
                    return (2.0 * u * inv_s2) * dens * (h - ratio * bmom)

                total = 0.0
                for lo, hi in zip(pts[:-1], pts[1:]):
                    val, _ = quad(integrand, lo, hi, epsabs=self.epsabs, epsrel=self.epsrel, limit=self.limit)
                    total += val
                return total

            out.append((_int_one(0), _int_one(1), _int_one(2)))
        return out[0], out[1]

    def evaluate_cavity_pair_vectors(
        self, s: float, pitch_deg: float, alpha: float, tw: float, tinf: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return dimensionless body-frame force vectors (f_bus_top, f_arr_bot)."""
        (gb, pb, fxb), (ga, pa, fxa) = self.incoming_moments(s, pitch_deg)
        r = math.sqrt(max(0.0, 0.5 * (1.0 - alpha) + alpha * tw / (tinf * s * s)))
        f_bus = np.array([fxb, 0.0, -(pb + r * _SQRT_PI * gb)], dtype=float)
        f_arr = np.array([fxa, 0.0, +(pa + r * _SQRT_PI * ga)], dtype=float)
        return f_bus, f_arr


@dataclass(frozen=True, slots=True)
class ParallelCavityForceResult:
    """Self-describing machine-readable output of one parallel-cavity force evaluation."""

    payload: dict[str, Any]

    @property
    def drag_n(self) -> float:
        return float(self.payload["force"]["drag_N"])

    @property
    def lift_z_ram_n(self) -> float:
        return float(self.payload["force"]["lift_z_ram_N"])

    @property
    def body_force_n(self) -> tuple[float, float, float]:
        f = self.payload["force"]["body_frame_N"]
        return (float(f[0]), float(f[1]), float(f[2]))

    @property
    def drag_coefficient(self) -> float:
        return float(self.payload["force"]["drag_coefficient_C_D"])

    @property
    def inverse_ballistic_coefficient_m2_kg(self) -> float | None:
        v = self.payload["force"]["inverse_ballistic_coefficient_m2_kg"]
        return None if v is None else float(v)

    def to_dict(self) -> dict[str, Any]:
        return dict(self.payload)

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.payload, indent=indent, allow_nan=False)


def compute_parallel_cavity_forces(
    *,
    geometry: ParallelCavityGeometry,
    atmosphere: CavityAtmosphereState,
    pitch_deg: float,
    sideslip_deg: float = 0.0,
    method: CavityMethod = "v3_pair_kinetic",
    surface_model: str = "sentman_diffuse",
    accommodation: float = 0.998,
    wall_temperature_k: float = 300.0,
    quad_epsabs: float = 1e-13,
    quad_epsrel: float = 1e-12,
    quad_limit: int = 200,
) -> ParallelCavityForceResult:
    """Evaluate free-molecular aerodynamic forces on a centred parallel-rectangle cavity.

    Routes all three methods (``v3_pair_kinetic``, ``v2_collimated_area``, and legacy
    ``v1_legacy_centroid``) through one shared, validated implementation.
    """
    if not isinstance(geometry, ParallelCavityGeometry):
        raise UnsupportedInputError("geometry must be a ParallelCavityGeometry instance", field="geometry")
    if not isinstance(atmosphere, CavityAtmosphereState):
        raise UnsupportedInputError("atmosphere must be a CavityAtmosphereState instance", field="atmosphere")
    if method not in SUPPORTED_METHODS:
        raise UnsupportedInputError(
            f"unsupported method {method!r}; expected one of {SUPPORTED_METHODS}", field="method"
        )
    if surface_model not in SUPPORTED_SURFACE_MODELS:
        raise UnsupportedInputError(
            f"surface_model {surface_model!r} is not supported by the parallel-cavity solver; "
            f"supported: {SUPPORTED_SURFACE_MODELS}. For CLL sensitivity without kinetic cavity "
            "integration, use FacetedFreeMolecularModel(gas_surface_model='cll').",
            field="surface_model",
        )
    pitch = _require_finite_float(pitch_deg, "pitch_deg")
    if not 0.0 <= pitch <= 180.0:
        raise UnsupportedInputError(f"pitch_deg must lie in [0, 180] deg, got {pitch}", field="pitch_deg")
    sideslip = _require_finite_float(sideslip_deg, "sideslip_deg")
    if abs(sideslip) > 1e-12:
        raise UnsupportedInputError(
            f"non-zero sideslip_deg ({sideslip}) is outside the implemented x-z pitch-plane cavity derivation; "
            "supply sideslip_deg=0.0",
            field="sideslip_deg",
        )
    alpha = _require_finite_float(accommodation, "accommodation")
    if not 0.0 <= alpha <= 1.0:
        raise UnsupportedInputError(f"accommodation must lie in [0, 1], got {alpha}", field="accommodation")
    tw = _require_finite_float(wall_temperature_k, "wall_temperature_k")
    if tw <= 0.0:
        raise UnsupportedInputError(f"wall_temperature_k must be > 0 K, got {tw}", field="wall_temperature_k")

    tinf = float(atmosphere.temperature_k)
    vrel = float(atmosphere.relative_speed_m_s)
    rad = math.radians(pitch)
    ca, sa = math.cos(rad), math.sin(rad)
    u_sc = np.array([ca, 0.0, sa], dtype=float)
    u_flow = (-ca, 0.0, -sa)

    proxy = bus_with_array_proxy(
        bus_length_m=geometry.bus_length_m,
        bus_width_m=geometry.bus_width_m,
        bus_height_m=geometry.bus_height_m,
        array_span_m=geometry.array_width_m,
        array_chord_m=geometry.bus_length_m,
        array_offset_m=geometry.array_offset_z_m,
    )
    vis_v1_raw = self_shadowing_visibility(proxy.facets, u_flow) if method == "v1_legacy_centroid" else None
    kin_quad = (
        ExactParallelCavityQuadrature(geometry, epsabs=quad_epsabs, epsrel=quad_epsrel, limit=quad_limit)
        if method == "v3_pair_kinetic"
        else None
    )

    f_total = np.zeros(3, dtype=float)
    per_species_raw: dict[str, dict[str, Any]] = {}
    rho_tot = 0.0
    n_tot = 0.0

    for sym in sorted(atmosphere.number_densities_m3):
        nd = float(atmosphere.number_densities_m3[sym])
        m_j = float(species_mass(sym))
        rho_j = nd * m_j
        rho_tot += rho_j
        n_tot += nd
        if nd <= 0.0:
            per_species_raw[sym] = {
                "number_density_m3": 0.0,
                "molecular_mass_kg": m_j,
                "mass_density_kg_m3": 0.0,
                "speed_ratio": vrel * math.sqrt(m_j / (2.0 * _KB * tinf)),
                "partial_dynamic_pressure_Pa": 0.0,
                "body_force_N": [0.0, 0.0, 0.0],
                "drag_N": 0.0,
                "lift_z_ram_N": 0.0,
            }
            continue

        s_j = vrel * math.sqrt(m_j / (2.0 * _KB * tinf))
        q_j = 0.5 * rho_j * (vrel ** 2)
        kin_pair = kin_quad.evaluate_cavity_pair_vectors(s_j, pitch, alpha, tw, tinf) if kin_quad is not None else None
        f_sp = np.zeros(3, dtype=float)

        for idx, fac in enumerate(proxy.facets):
            n_vec = np.asarray(fac.normal_body, dtype=float)
            mu = float(n_vec @ u_sc)
            if abs(mu) <= 1e-12:
                mu = 0.0
            ell = math.sqrt(max(0.0, 1.0 - mu * mu))
            cd, cl = _sentman_cd_cl(s_j, mu, alpha, tw, tinf)
            area = fac.area_m2
            if ell > 1e-12:
                w_hat = (n_vec - mu * u_sc) / ell
                f_sent = area * q_j * (-cd * u_sc - cl * w_hat)
            else:
                f_sent = area * q_j * (-cd * u_sc)

            is_bus_top = (abs(fac.centroid_body[2] - geometry.bus_top_z_m) < 1e-9 and fac.normal_body[2] > 0.9)
            is_arr_bot = (abs(fac.centroid_body[2] - geometry.array_offset_z_m) < 1e-9 and fac.normal_body[2] < -0.9)

            if method == "v1_legacy_centroid":
                assert vis_v1_raw is not None
                chi_v1 = 1.0 if (mu < 0.0 or vis_v1_raw[idx]) else 0.0
                f_sp += chi_v1 * f_sent
            elif method == "v2_collimated_area":
                if is_bus_top and sa > 1e-12:
                    chi_v2 = min(1.0, geometry.gap_m * abs(ca / sa) / geometry.bus_length_m)
                elif is_arr_bot and sa < -1e-12:
                    chi_v2 = 1.0 - geometry.bus_to_array_width_ratio * max(
                        0.0, 1.0 - geometry.gap_m * abs(ca / sa) / geometry.bus_length_m
                    )
                else:
                    chi_v2 = 1.0
                f_sp += chi_v2 * f_sent
            else:
                assert kin_pair is not None
                if is_bus_top:
                    f_sp += area * q_j * kin_pair[0]
                elif is_arr_bot:
                    f_sp += area * q_j * kin_pair[1]
                else:
                    f_sp += f_sent

        f_total += f_sp
        d_sp = float(-(f_sp @ u_sc))
        l_sp = float(-f_sp[0] * sa + f_sp[2] * ca)
        per_species_raw[sym] = {
            "number_density_m3": nd,
            "molecular_mass_kg": m_j,
            "mass_density_kg_m3": rho_j,
            "speed_ratio": s_j,
            "partial_dynamic_pressure_Pa": q_j,
            "body_force_N": [float(f_sp[0]), float(f_sp[1]), float(f_sp[2])],
            "drag_N": d_sp,
            "lift_z_ram_N": l_sp,
        }

    if rho_tot <= 0.0:
        raise UnsupportedInputError("total atmospheric mass density must be > 0 kg/m^3", field="number_densities_m3")

    q_tot = 0.5 * rho_tot * (vrel ** 2)
    drag_n = float(-(f_total @ u_sc))
    lift_n = float(-f_total[0] * sa + f_total[2] * ca)
    f_mag = float(np.linalg.norm(f_total))
    a_ref = geometry.reference_area_m2
    cd_tot = drag_n / (q_tot * a_ref)
    cl_tot = lift_n / (q_tot * a_ref)
    drag_area = drag_n / q_tot
    if geometry.mass_kg is not None:
        acc_body = [float(c / geometry.mass_kg) for c in f_total]
        gamma_eff = drag_area / geometry.mass_kg
    else:
        acc_body = None
        gamma_eff = None

    species_out: dict[str, dict[str, Any]] = {}
    for sym, rec in per_species_raw.items():
        species_out[sym] = {
            **rec,
            "mass_fraction": rec["mass_density_kg_m3"] / rho_tot,
            "drag_fraction": (rec["drag_N"] / drag_n) if abs(drag_n) > 1e-30 else 0.0,
        }

    mfp_m = 1.0 / (math.sqrt(2.0) * n_tot * _SIGMA_REF_M2)
    l_char = max(geometry.bus_length_m, geometry.array_width_m)
    kn_est = mfp_m / l_char

    canonical_input = {
        "geometry": geometry.to_dict(),
        "atmosphere": {
            "state_label": atmosphere.state_label,
            "temperature_k": tinf,
            "relative_speed_m_s": vrel,
            "velocity_convention": atmosphere.velocity_convention,
            "number_densities_m3": {k: float(atmosphere.number_densities_m3[k]) for k in sorted(atmosphere.number_densities_m3)},
        },
        "pitch_deg": pitch,
        "sideslip_deg": sideslip,
        "method": method,
        "surface_model": surface_model,
        "accommodation": alpha,
        "wall_temperature_k": tw,
        "quad_epsabs": quad_epsabs,
        "quad_epsrel": quad_epsrel,
        "quad_limit": quad_limit,
    }
    input_sha = hashlib.sha256(
        json.dumps(canonical_input, sort_keys=True, allow_nan=False).encode("utf-8")
    ).hexdigest()

    method_notes = {
        "v3_pair_kinetic": (
            "Corrected Paper III method: exact analytic horizontal Gaussian moments plus adaptive 1D "
            "velocity-space quadrature across the parallel bus-top / array-underside cavity under a "
            "single-impact shifted Maxwellian."
        ),
        "v2_collimated_area": (
            "Continuous collimated exposed-area baseline: analytic geometric shadow overlap between "
            "the parallel plates with zero centroid discontinuity and zero finite-thermal-spread spillover."
        ),
        "v1_legacy_centroid": (
            "Explicit legacy reproduction mode only: binary centroid ray-cast visibility reproducing the "
            "artificial discontinuities documented in Paper III."
        ),
    }

    payload: dict[str, Any] = {
        "schema": "waynestark-parallel-cavity-force/1",
        "status": "ok",
        "selected_method": method,
        "legacy_reproduction_mode": method == "v1_legacy_centroid",
        "method_description": method_notes[method],
        "force": {
            "units": {
                "force": "N",
                "acceleration": "m/s^2",
                "drag_area": "m^2",
                "dynamic_pressure": "Pa",
                "mass_density": "kg/m^3",
                "inverse_ballistic_coefficient": "m^2/kg",
            },
            "body_frame_N": [float(f_total[0]), float(f_total[1]), float(f_total[2])],
            "drag_N": drag_n,
            "lift_z_ram_N": lift_n,
            "magnitude_N": f_mag,
            "drag_coefficient_C_D": cd_tot,
            "lift_coefficient_C_L": cl_tot,
            "reference_area_m2": a_ref,
            "drag_area_m2": drag_area,
            "dynamic_pressure_Pa": q_tot,
            "total_mass_density_kg_m3": rho_tot,
            "acceleration_body_m_s2": acc_body,
            "inverse_ballistic_coefficient_m2_kg": gamma_eff,
        },
        "coordinate_frame_and_velocity_convention": {
            "frame": "spacecraft_body_xz_pitch_plane",
            "axes_definition": (
                "+x along shared bus/array length L_x; +y along array span W_a; "
                "+z perpendicular to bus top toward the offset solar array (z_arr = H_b/2 + gap_m)"
            ),
            "pitch_deg": pitch,
            "sideslip_deg": sideslip,
            "velocity_convention": atmosphere.velocity_convention,
            "velocity_definition": "v_rel = v_eci - omega_earth x r_eci - u_wind (spacecraft velocity relative to atmosphere)",
            "spacecraft_velocity_unit_body": [ca, 0.0, sa],
            "incoming_flow_unit_body": [-ca, 0.0, -sa],
            "drag_definition": "drag_N = -dot(body_frame_N, spacecraft_velocity_unit_body) = dot(body_frame_N, incoming_flow_unit_body)",
            "orbit_propagator_coupling": {
                "acceleration_transform": "a_drag_eci = (1 / mass_kg) * (R_body_to_eci @ F_body_N)",
                "ram_plane_basis": (
                    "For pitch theta in the local ram-vertical plane: x_ram = v_rel / ||v_rel||, "
                    "z_ram = unit(r_hat - (r_hat . x_ram) x_ram), y_ram = z_ram x x_ram; "
                    "F_eci = (-drag_N) * x_ram + lift_z_ram_N * z_ram + F_y * y_ram"
                ),
            },
        },
        "geometry": geometry.to_dict(),
        "atmosphere": {
            "state_label": atmosphere.state_label,
            "units": {"number_density": "m^-3", "temperature": "K", "speed": "m/s", "length": "m"},
            "temperature_k": tinf,
            "relative_speed_m_s": vrel,
            "total_number_density_m3": n_tot,
            "total_mass_density_kg_m3": rho_tot,
            "mean_molecular_mass_kg": rho_tot / n_tot,
            "estimated_mean_free_path_m": mfp_m,
            "estimated_knudsen_number": kn_est,
            "number_densities_m3": {k: float(atmosphere.number_densities_m3[k]) for k in sorted(atmosphere.number_densities_m3)},
        },
        "surface_model": {
            "name": surface_model,
            "accommodation": alpha,
            "wall_temperature_k": tw,
            "units": {"wall_temperature": "K"},
            "provenance_note": (
                "Energy accommodation and wall temperature are caller-supplied model parameters "
                "(Paper III nominal alpha=0.998, T_w=300 K are literature-adopted reference values, not fitted to flight data)."
            ),
        },
        "species_contributions": species_out,
        "numerical_tolerances_and_regime": {
            "quadrature_epsabs": quad_epsabs if method == "v3_pair_kinetic" else None,
            "quadrature_epsrel": quad_epsrel if method == "v3_pair_kinetic" else None,
            "quadrature_limit": quad_limit if method == "v3_pair_kinetic" else None,
            "supported_physical_regime": (
                "Free-molecular single-impact regime (Kn >> 1), shifted Maxwellian velocity distribution, "
                "centred parallel rectangular bus-plus-array geometry (W_a >= W_b > 0, gap > 0), zero sideslip."
            ),
            "limitations": [
                "Single-impact free-molecular assumption; secondary particle reflections / DSMC trapping are not modelled.",
                "Parallel-pair cavity integral omits exterior 3D bus-sidewall overhang occlusion (V3-full; <=0.144% on Paper III proxy).",
                "Quantifies physical/numerical model output under supplied inputs; does not establish an observational flight-data error margin.",
            ],
        },
        "provenance": {
            "package_name": "waynestark-species-resolved-molecular-drag",
            "package_version": __version__,
            "module": __name__,
            "input_sha256": input_sha,
        },
    }
    return ParallelCavityForceResult(payload=payload)


_ALLOWED_REQUEST_KEYS: frozenset[str] = frozenset({
    "preset",
    "geometry",
    "atmosphere",
    "pitch_deg",
    "sideslip_deg",
    "method",
    "surface_model",
    "accommodation",
    "wall_temperature_k",
    "mass_kg",
    "quad_epsabs",
    "quad_epsrel",
    "quad_limit",
})

_ALLOWED_GEOMETRY_KEYS: frozenset[str] = frozenset({
    "bus_length_m",
    "bus_width_m",
    "bus_height_m",
    "array_width_m",
    "array_length_m",
    "gap_m",
    "mass_kg",
    "name",
})

_ALLOWED_ATMOSPHERE_KEYS: frozenset[str] = frozenset({
    "number_densities_m3",
    "temperature_k",
    "relative_speed_m_s",
    "velocity_convention",
    "state_label",
})


def evaluate_parallel_cavity_request(request: Mapping[str, Any]) -> dict[str, Any]:
    """Evaluate a JSON-like request mapping, rejecting unknown/unsupported fields explicitly."""
    try:
        if not isinstance(request, Mapping):
            raise UnsupportedInputError("request must be a JSON object/mapping")

        unknown_top = sorted(str(k) for k in request.keys() if str(k) not in _ALLOWED_REQUEST_KEYS)
        if unknown_top:
            raise UnsupportedInputError(
                f"unsupported/unknown top-level request field(s): {unknown_top}; "
                f"supported fields are {sorted(_ALLOWED_REQUEST_KEYS)}",
                field=unknown_top[0],
            )

        preset = request.get("preset")
        if preset is not None and preset != "starlink-reference":
            raise UnsupportedInputError(
                f"unsupported preset {preset!r}; supported presets: ['starlink-reference']",
                field="preset",
            )
        geom_raw = request.get("geometry")
        if preset == "starlink-reference" and geom_raw is None:
            geom = starlink_like_cavity(mass_kg=request.get("mass_kg", 297.0))
        elif isinstance(geom_raw, Mapping):
            unknown_geom = sorted(str(k) for k in geom_raw.keys() if str(k) not in _ALLOWED_GEOMETRY_KEYS)
            if unknown_geom:
                raise UnsupportedInputError(
                    f"unsupported/unknown geometry field(s): {unknown_geom}; "
                    "implemented parallel-rectangle family accepts "
                    "bus_length_m, bus_width_m, bus_height_m, array_width_m, gap_m, optional mass_kg, optional name "
                    "(and optional array_length_m strictly equal to bus_length_m)",
                    field=f"geometry.{unknown_geom[0]}",
                )
            if "array_length_m" in geom_raw and geom_raw["array_length_m"] is not None:
                arr_len = _require_finite_float(geom_raw["array_length_m"], "geometry.array_length_m")
                bus_len = _require_finite_float(geom_raw.get("bus_length_m"), "geometry.bus_length_m")
                if arr_len <= 0.0:
                    raise UnsupportedInputError(
                        f"geometry.array_length_m must be > 0, got {arr_len}",
                        field="geometry.array_length_m",
                    )
                if abs(arr_len - bus_len) > 1e-12 * max(1.0, abs(bus_len)):
                    raise UnsupportedInputError(
                        f"unsupported geometry: array_length_m ({arr_len} m) != bus_length_m ({bus_len} m); "
                        "implemented centred parallel-rectangle cavity formulation requires equal bus and array x-length",
                        field="geometry.array_length_m",
                    )
            geom = ParallelCavityGeometry(
                bus_length_m=geom_raw.get("bus_length_m"),  # type: ignore[arg-type]
                bus_width_m=geom_raw.get("bus_width_m"),  # type: ignore[arg-type]
                bus_height_m=geom_raw.get("bus_height_m"),  # type: ignore[arg-type]
                array_width_m=geom_raw.get("array_width_m"),  # type: ignore[arg-type]
                gap_m=geom_raw.get("gap_m"),  # type: ignore[arg-type]
                mass_kg=geom_raw.get("mass_kg", request.get("mass_kg")),
                name=str(geom_raw.get("name") or "custom_parallel_cavity"),
            )
        else:
            raise UnsupportedInputError(
                "request must supply a 'geometry' object or preset='starlink-reference'", field="geometry"
            )

        atm_raw = request.get("atmosphere")
        if preset == "starlink-reference" and atm_raw is None:
            atm = starlink_reference_atmosphere()
        elif isinstance(atm_raw, Mapping):
            unknown_atm = sorted(str(k) for k in atm_raw.keys() if str(k) not in _ALLOWED_ATMOSPHERE_KEYS)
            if unknown_atm:
                raise UnsupportedInputError(
                    f"unsupported/unknown atmosphere field(s): {unknown_atm}; "
                    f"supported fields are {sorted(_ALLOWED_ATMOSPHERE_KEYS)}",
                    field=f"atmosphere.{unknown_atm[0]}",
                )
            atm = CavityAtmosphereState(
                number_densities_m3=atm_raw.get("number_densities_m3"),  # type: ignore[arg-type]
                temperature_k=atm_raw.get("temperature_k"),  # type: ignore[arg-type]
                relative_speed_m_s=atm_raw.get("relative_speed_m_s"),  # type: ignore[arg-type]
                velocity_convention=str(atm_raw.get("velocity_convention") or "spacecraft_relative_to_atmosphere"),
                state_label=str(atm_raw.get("state_label") or "caller_supplied_state"),
            )
        else:
            raise UnsupportedInputError(
                "request must supply an 'atmosphere' object or preset='starlink-reference'", field="atmosphere"
            )

        res = compute_parallel_cavity_forces(
            geometry=geom,
            atmosphere=atm,
            pitch_deg=request.get("pitch_deg", 90.0),  # type: ignore[arg-type]
            sideslip_deg=request.get("sideslip_deg", 0.0),  # type: ignore[arg-type]
            method=request.get("method", "v3_pair_kinetic"),  # type: ignore[arg-type]
            surface_model=str(request.get("surface_model") or "sentman_diffuse"),
            accommodation=request.get("accommodation", 0.998),  # type: ignore[arg-type]
            wall_temperature_k=request.get("wall_temperature_k", 300.0),  # type: ignore[arg-type]
            quad_epsabs=request.get("quad_epsabs", 1e-13),  # type: ignore[arg-type]
            quad_epsrel=request.get("quad_epsrel", 1e-12),  # type: ignore[arg-type]
            quad_limit=request.get("quad_limit", 200),  # type: ignore[arg-type]
        )
        return res.to_dict()
    except UnsupportedInputError as exc:
        return exc.to_dict()
