"""Standalone unit, interface, and verification tests for waynestark-species-resolved-molecular-drag (Paper III)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

from thermosphere_consequence import (
    CavityAtmosphereState,
    ParallelCavityGeometry,
    UnsupportedInputError,
    compute_parallel_cavity_forces,
    evaluate_parallel_cavity_request,
    starlink_like_cavity,
    starlink_reference_atmosphere,
)
from thermosphere_consequence.aerodynamics.kernels import sentman_diffuse

REPO = Path(__file__).resolve().parents[1]


def test_sentman_grazing_limit_and_high_speed_asymptotic_separation() -> None:
    cd0, cl0 = sentman_diffuse(8.15, 0.0, 0.998, 300.0, 923.9803476408316)
    assert math.isclose(cd0, 1.0 / (math.sqrt(math.pi) * 8.15), rel_tol=1e-12)
    assert cl0 > 0.0

    # True s -> inf limit for 45 deg bus top (illuminated fraction 0.9*cot(45)/2.8) at alpha=0.998
    mu = math.sin(math.radians(45.0))
    frac = 0.9 / 2.8
    r_inf = math.sqrt(0.5 * (1.0 - 0.998))
    cd_inf = frac * (2.0 * mu * (1.0 + 0.5 * math.sqrt(math.pi) * mu * r_inf))
    assert math.isclose(cd_inf, 0.463576666646, rel_tol=1e-8)


def test_public_callable_reproduces_frozen_paper3_reference_evidence() -> None:
    diag = json.loads((REPO / "evidence/referee_revision_diagnostics.json").read_text(encoding="utf-8"))
    static90 = diag["paper3"]["broadside_90deg_summary"]["static_drag_N"]
    geom = starlink_like_cavity()
    atm = starlink_reference_atmosphere()

    for method, key in (
        ("v1_legacy_centroid", "V1"),
        ("v2_collimated_area", "V2"),
        ("v3_pair_kinetic", "V3_pair"),
    ):
        res = compute_parallel_cavity_forces(
            geometry=geom,
            atmosphere=atm,
            pitch_deg=90.0,
            method=method,  # type: ignore[arg-type]
            accommodation=0.998,
            wall_temperature_k=300.0,
        )
        assert math.isclose(res.drag_n, float(static90[key]), rel_tol=1e-12)
        payload = res.to_dict()
        assert payload["selected_method"] == method
        assert payload["legacy_reproduction_mode"] is (method == "v1_legacy_centroid")
        assert "N2" in payload["species_contributions"] and "O" in payload["species_contributions"]

    # Also cross-check 0 deg and 30 deg against full_181_integer_attitude_rows
    rows_by_angle = {float(r["pitch_deg"]): r for r in diag["paper3"]["full_181_integer_attitude_rows"]}
    for ang in (0.0, 30.0):
        row = rows_by_angle[ang]
        r_v3 = compute_parallel_cavity_forces(geometry=geom, atmosphere=atm, pitch_deg=ang, method="v3_pair_kinetic")
        r_v2 = compute_parallel_cavity_forces(geometry=geom, atmosphere=atm, pitch_deg=ang, method="v2_collimated_area")
        assert math.isclose(r_v3.drag_n, float(row["drag_v3_kinetic_cavity_N"]), rel_tol=1e-12)
        assert math.isclose(r_v2.drag_n, float(row["drag_v2_collimated_area_N"]), rel_tol=1e-12)


def test_public_cli_examples_and_schema_fields() -> None:
    for cfg_rel in ("examples/reference_starlink_proxy.json", "examples/compact_deep_cavity.json"):
        cp = subprocess.run(
            [sys.executable, "-m", "thermosphere_consequence.cli.main", "cavity-force", "--config", str(REPO / cfg_rel), "--format", "json"],
            cwd=str(REPO),
            capture_output=True,
            text=True,
            check=True,
        )
        out = json.loads(cp.stdout)
        assert out["status"] == "ok"
        assert out["selected_method"] == "v3_pair_kinetic"
        assert out["legacy_reproduction_mode"] is False
        for req_key in (
            "force",
            "coordinate_frame_and_velocity_convention",
            "geometry",
            "atmosphere",
            "surface_model",
            "species_contributions",
            "numerical_tolerances_and_regime",
            "provenance",
        ):
            assert req_key in out
        assert len(out["force"]["body_frame_N"]) == 3
        assert out["force"]["drag_N"] > 0.0
        assert out["force"]["units"]["force"] == "N"


def test_unsupported_inputs_rejected_explicitly() -> None:
    atm = starlink_reference_atmosphere()
    geom = starlink_like_cavity()

    # Array narrower than bus (outside implemented W_a >= W_b family)
    with pytest.raises(UnsupportedInputError):
        ParallelCavityGeometry(bus_length_m=2.0, bus_width_m=2.0, bus_height_m=0.2, array_width_m=1.5, gap_m=0.5)

    # Non-positive gap
    with pytest.raises(UnsupportedInputError):
        ParallelCavityGeometry(bus_length_m=2.0, bus_width_m=1.0, bus_height_m=0.2, array_width_m=2.0, gap_m=0.0)

    # Non-finite temperature / unknown species / unsupported velocity convention
    with pytest.raises(UnsupportedInputError):
        CavityAtmosphereState(number_densities_m3={"O": 1e15}, temperature_k=float("nan"), relative_speed_m_s=7500.0)
    with pytest.raises(UnsupportedInputError):
        CavityAtmosphereState(number_densities_m3={"CO2": 1e15}, temperature_k=900.0, relative_speed_m_s=7500.0)
    with pytest.raises(UnsupportedInputError):
        CavityAtmosphereState(
            number_densities_m3={"O": 1e15},
            temperature_k=900.0,
            relative_speed_m_s=7500.0,
            velocity_convention="atmosphere_relative_to_spacecraft",
        )

    # Non-zero sideslip & unsupported surface model via structured request interface
    r_side = evaluate_parallel_cavity_request({"preset": "starlink-reference", "sideslip_deg": 5.0})
    assert r_side["status"] == "unsupported_input" and r_side["field"] == "sideslip_deg"
    r_cll = evaluate_parallel_cavity_request({"preset": "starlink-reference", "surface_model": "cll"})
    assert r_cll["status"] == "unsupported_input" and r_cll["field"] == "surface_model"
    with pytest.raises(UnsupportedInputError):
        compute_parallel_cavity_forces(geometry=geom, atmosphere=atm, pitch_deg=45.0, method="unknown_method")  # type: ignore[arg-type]


def test_transferability_pilot_evidence_consistency() -> None:
    pilot_p = REPO / "evidence/cavity_transferability_pilot.json"
    assert pilot_p.is_file()
    pilot = json.loads(pilot_p.read_text(encoding="utf-8"))
    assert pilot["summary"]["total_cases"] == 36
    assert pilot["summary"]["mc_verified_cases"] == 27
    assert pilot["summary"]["max_mc_drag_z_score"] <= 3.5
    assert pilot["summary"]["max_mc_lift_z_score"] <= 3.0

    # Verify live callable reproduces compact_350km_p45 from examples/compact_deep_cavity.json
    cfg = json.loads((REPO / "examples/compact_deep_cavity.json").read_text(encoding="utf-8"))
    live = evaluate_parallel_cavity_request(cfg)
    row = next(r for r in pilot["cases"] if r["case_id"] == "compact_350km_p45")
    assert math.isclose(live["force"]["drag_N"], row["drag_v3_pair_N"], rel_tol=1e-12)
    assert math.isclose(live["force"]["lift_z_ram_N"], row["lift_v3_pair_N"], rel_tol=1e-12)


def test_verify_all_claims_passes() -> None:
    cp = subprocess.run([sys.executable, str(REPO / "verify_all_claims.py")], cwd=str(REPO), capture_output=True, text=True, check=True)
    assert "OVERALL: PASS" in cp.stdout
