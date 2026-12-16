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

    # Non-zero sideslip, unsupported surface model, mismatched array_length_m, and unknown keys rejected explicitly
    r_side = evaluate_parallel_cavity_request({"preset": "starlink-reference", "sideslip_deg": 5.0})
    assert r_side["status"] == "unsupported_input" and r_side["field"] == "sideslip_deg"
    r_cll = evaluate_parallel_cavity_request({"preset": "starlink-reference", "surface_model": "cll"})
    assert r_cll["status"] == "unsupported_input" and r_cll["field"] == "surface_model"

    # R4 counterexample: mismatched geometry.array_length_m=12.0 on 1.2 m bus MUST be rejected, never silently ignored
    compact = json.loads((REPO / "examples/compact_deep_cavity.json").read_text(encoding="utf-8"))
    bad_arr_len = json.loads(json.dumps(compact))
    bad_arr_len["geometry"]["array_length_m"] = 12.0
    r_len = evaluate_parallel_cavity_request(bad_arr_len)
    assert r_len["status"] == "unsupported_input" and r_len["field"] == "geometry.array_length_m"

    # Equal array_length_m == bus_length_m is accepted explicitly
    ok_arr_len = json.loads(json.dumps(compact))
    ok_arr_len["geometry"]["array_length_m"] = 1.2
    r_len_ok = evaluate_parallel_cavity_request(ok_arr_len)
    assert r_len_ok["status"] == "ok"

    # Misspelled / unknown extra keys rejected explicitly at top-level, geometry, and atmosphere
    bad_extra = json.loads(json.dumps(compact))
    bad_extra["geometry"]["bus_lentgh_m"] = 99.0
    r_extra = evaluate_parallel_cavity_request(bad_extra)
    assert r_extra["status"] == "unsupported_input" and "bus_lentgh_m" in (r_extra.get("field") or "")

    bad_top = {**compact, "unknown_flag": True}
    r_top = evaluate_parallel_cavity_request(bad_top)
    assert r_top["status"] == "unsupported_input" and r_top["field"] == "unknown_flag"

    with pytest.raises(UnsupportedInputError):
        compute_parallel_cavity_forces(geometry=geom, atmosphere=atm, pitch_deg=45.0, method="unknown_method")  # type: ignore[arg-type]


def test_http_app_startup_openapi_and_cavity_force_parity() -> None:
    fastapi = pytest.importorskip("fastapi")
    assert fastapi is not None
    from fastapi.testclient import TestClient
    from thermosphere_consequence.api.app import create_app

    app = create_app()
    client = TestClient(app)

    # 1. Existing /health and OpenAPI generation work cleanly
    r_health = client.get("/health")
    assert r_health.status_code == 200
    r_oa = client.get("/openapi.json")
    assert r_oa.status_code == 200
    schema = r_oa.json()
    assert "/cavity-force" in schema["paths"]
    assert "CavityForceRequest" in schema["components"]["schemas"]
    assert "CavityUnsupportedResponse" in schema["components"]["schemas"]

    # 2. Both supplied examples return HTTP 200 and match evaluate_parallel_cavity_request() identically
    for cfg_rel in ("examples/reference_starlink_proxy.json", "examples/compact_deep_cavity.json"):
        req = json.loads((REPO / cfg_rel).read_text(encoding="utf-8"))
        expected = evaluate_parallel_cavity_request(req)
        resp = client.post("/cavity-force", json=req)
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["data"] == expected

    # 3. Verify OpenAPI 422 contract and validate ALL representative HTTP 422 bodies against declared schema
    from thermosphere_consequence.api.models import CavityUnsupportedResponse

    resp_422_schema_ref = (
        schema["paths"]["/cavity-force"]["post"]["responses"]["422"]["content"]["application/json"]["schema"]["$ref"]
    )
    assert resp_422_schema_ref == "#/components/schemas/CavityUnsupportedResponse"
    oa_422 = schema["components"]["schemas"]["CavityUnsupportedResponse"]
    oa_required = set(oa_422["required"])
    oa_allowed = set(oa_422["properties"].keys())

    def _assert_matches_openapi_422(resp_obj: object, label: str) -> dict:
        assert resp_obj.status_code == 422, f"Expected 422 for {label}, got {resp_obj.status_code}: {resp_obj.text}"
        body_422 = resp_obj.json()
        assert oa_required.issubset(set(body_422.keys())), f"{label} missing required OpenAPI keys: {body_422}"
        assert set(body_422.keys()).issubset(oa_allowed), f"{label} has extra keys outside OpenAPI schema: {body_422}"
        validated = CavityUnsupportedResponse.model_validate(body_422)
        assert validated.status == "unsupported_input"
        assert isinstance(validated.reason, str) and validated.reason.strip()
        assert isinstance(validated.supported_capability, dict)
        assert isinstance(validated.provenance, dict)
        return body_422

    compact = json.loads((REPO / "examples/compact_deep_cavity.json").read_text(encoding="utf-8"))
    missing_gap = json.loads(json.dumps(compact))
    del missing_gap["geometry"]["gap_m"]
    invalid_cases = [
        ("pitch_200", {**compact, "pitch_deg": 200.0}),
        ("sideslip_5", {**compact, "sideslip_deg": 5.0}),
        ("surface_cll", {**compact, "surface_model": "cll"}),
        ("species_co2", {**compact, "atmosphere": {**compact["atmosphere"], "number_densities_m3": {"CO2": 1e14}}}),
        ("array_length_12", {**compact, "geometry": {**compact["geometry"], "array_length_m": 12.0}}),
        ("unknown_geom_key", {**compact, "geometry": {**compact["geometry"], "unexpected_dim_m": 4.0}}),
        ("unknown_top_key", {**compact, "unexpected_top_flag": True}),
        ("missing_required_gap_m", missing_gap),
        ("wrong_type_pitch", {**compact, "pitch_deg": "not-a-number"}),
    ]
    for label, bad in invalid_cases:
        body_422 = _assert_matches_openapi_422(client.post("/cavity-force", json=bad), label)
        if label == "unknown_geom_key":
            assert body_422["field"] == "geometry.unexpected_dim_m"
        elif label == "missing_required_gap_m":
            assert body_422["field"] == "geometry.gap_m"

    # Malformed JSON syntax also returns HTTP 422 conforming to CavityUnsupportedResponse
    resp_malformed = client.post(
        "/cavity-force",
        content=b"{not valid json",
        headers={"content-type": "application/json"},
    )
    _assert_matches_openapi_422(resp_malformed, "malformed_json")

    # Other routes keep FastAPI's standard validation error envelope unchanged
    resp_drag_bad = client.post("/drag", json={"unexpected": 1})
    assert resp_drag_bad.status_code == 422
    assert isinstance(resp_drag_bad.json().get("detail"), list)


def test_transferability_pilot_evidence_consistency() -> None:
    pilot_p = REPO / "evidence/cavity_transferability_pilot.json"
    assert pilot_p.is_file()
    pilot = json.loads(pilot_p.read_text(encoding="utf-8"))
    s = pilot["summary"]
    assert s["total_cases"] == 36
    assert s["mc_verified_cases"] == 27
    assert s["mc_drag_within_individual_ci95_count"] == 25
    assert s["mc_nonzero_lift_within_individual_ci95_count"] == 13
    assert s["mc_nonzero_lift_cases"] == 15
    assert s["mc_symmetry_zero_lift_cases_excluded_from_lift_coverage"] == 12
    assert s["all_pass_3p5_se_criterion"] is True
    assert s["max_mc_drag_z_score"] <= 3.5
    assert s["max_mc_lift_z_score"] <= 3.0
    assert abs(s["v3_speedup_over_mc_matched27"] - 35.99118422) < 1e-4

    # Verify live callable reproduces compact_350km_p45 from examples/compact_deep_cavity.json
    cfg = json.loads((REPO / "examples/compact_deep_cavity.json").read_text(encoding="utf-8"))
    live = evaluate_parallel_cavity_request(cfg)
    row = next(r for r in pilot["cases"] if r["case_id"] == "compact_350km_p45")
    assert math.isclose(live["force"]["drag_N"], row["drag_v3_pair_N"], rel_tol=1e-12)
    assert math.isclose(live["force"]["lift_z_ram_N"], row["lift_v3_pair_N"], rel_tol=1e-12)


def test_manuscript_1d_equations_and_appendix_moments_match_solver() -> None:
    """Independently re-implement Section 4.4 Eqs. (12)-(18) and Appendix A Eqs. (19)-(24)
    directly from the manuscript text (without importing private solver helpers) and verify
    agreement with compute_parallel_cavity_forces across geometries, attitudes, and mixtures.
    """
    from scipy.integrate import quad
    from thermosphere_consequence.aerodynamics.proxy_geometry import bus_with_array_proxy
    from thermosphere_consequence.domain.constants import K_B
    from thermosphere_consequence.domain.species import species_mass

    sqrt_pi = math.sqrt(math.pi)
    kb = float(K_B.value)

    def _trunc_moments_from_appendix_a(lo: float, hi: float, h: float) -> tuple[float, float, float]:
        al = lo - h
        ar = hi - h
        if al >= 0.0:
            z = 0.5 * (math.erfc(al) - math.erfc(ar))
        elif ar <= 0.0:
            z = 0.5 * (math.erfc(-ar) - math.erfc(-al))
        else:
            z = 0.5 * (math.erf(ar) - math.erf(al))
        el = math.exp(-(al * al)) if abs(al) < 27.0 else 0.0
        er = math.exp(-(ar * ar)) if abs(ar) < 27.0 else 0.0
        m1 = h * z + (el - er) / (2.0 * sqrt_pi)
        m2 = (h * h + 0.5) * z + ((lo + h) * el - (hi + h) * er) / (2.0 * sqrt_pi)
        return z, m1, m2

    def _b0_b1_from_appendix_a(u: float, h: float, geom: ParallelCavityGeometry) -> tuple[float, float]:
        a = (geom.bus_length_m / geom.gap_m) * u
        if a <= 1e-13:
            return 0.0, 0.0
        b = 0.5 * (geom.array_width_m - geom.bus_width_m) * u / geom.gap_m
        c = 0.5 * (geom.array_width_m + geom.bus_width_m) * u / geom.gap_m
        zl, m1l, m2l = _trunc_moments_from_appendix_a(-a, 0.0, h)
        zr, m1r, m2r = _trunc_moments_from_appendix_a(0.0, a, h)
        e_phix = zl + zr + (m1l - m1r) / a
        e_cx_phix = m1l + m1r + (m2l - m2r) / a
        if b >= 26.0:
            e_phiy = 1.0
        else:
            eb = math.exp(-(b * b)) if b < 27.0 else 0.0
            ec = math.exp(-(c * c)) if c < 27.0 else 0.0
            e_phiy = math.erf(b) + (c * (math.erfc(b) - math.erfc(c)) + (ec - eb) / sqrt_pi) / (c - b)
        return e_phix * e_phiy, e_cx_phix * e_phiy

    def _evaluate_manuscript_v3_pair(
        geom: ParallelCavityGeometry,
        atm: CavityAtmosphereState,
        pitch_deg: float,
        alpha: float,
        tw: float,
    ) -> tuple[tuple[float, float, float], float, float]:
        rad = math.radians(pitch_deg)
        ca, sa = math.cos(rad), math.sin(rad)
        u_sc = (ca, 0.0, sa)
        proxy = bus_with_array_proxy(
            bus_length_m=geom.bus_length_m,
            bus_width_m=geom.bus_width_m,
            bus_height_m=geom.bus_height_m,
            array_span_m=geom.array_width_m,
            array_chord_m=geom.bus_length_m,
            array_offset_m=geom.array_offset_z_m,
        )
        fx_tot = fy_tot = fz_tot = 0.0
        for sym, nd in atm.number_densities_m3.items():
            if nd <= 0.0:
                continue
            m_j = float(species_mass(sym))
            s_j = atm.relative_speed_m_s * math.sqrt(m_j / (2.0 * kb * atm.temperature_k))
            q_j = 0.5 * m_j * nd * (atm.relative_speed_m_s ** 2)
            r_j = math.sqrt(max(0.0, 0.5 * (1.0 - alpha) + alpha * tw / (atm.temperature_k * s_j * s_j)))
            h_j = -s_j * ca

            # Cavity faces delta=+1 (bus top) and delta=-1 (array underside) via Eqs. (12)-(17)
            for delta, kappa, area in (
                (1.0, 1.0, geom.bus_top_area_m2),
                (-1.0, geom.bus_width_m / geom.array_width_m, geom.array_area_m2),
            ):
                mu_d = delta * s_j * sa
                if mu_d < -18.0:
                    gamma_d = p_d = x_d = 0.0
                else:
                    upper = max(14.0, mu_d + 12.0)
                    pts = sorted({0.0, upper} | {x for x in (mu_d - 6.0, mu_d - 2.0, mu_d, mu_d + 2.0, mu_d + 6.0) if 0.0 < x < upper})

                    def _eval_int(fn) -> float:
                        acc = 0.0
                        for lo, hi in zip(pts[:-1], pts[1:]):
                            val, _ = quad(fn, lo, hi, epsabs=1e-13, epsrel=1e-12, limit=200)
                            acc += val
                        return acc

                    def _p_u(u: float) -> float:
                        du = u - mu_d
                        return 0.0 if du * du > 700.0 else math.exp(-(du * du)) / sqrt_pi

                    gamma_d = _eval_int(lambda u: (u / s_j) * _p_u(u) * (1.0 - kappa * _b0_b1_from_appendix_a(u, h_j, geom)[0]))
                    p_d = _eval_int(lambda u: (2.0 * u * u / (s_j * s_j)) * _p_u(u) * (1.0 - kappa * _b0_b1_from_appendix_a(u, h_j, geom)[0]))
                    x_d = _eval_int(lambda u: (2.0 * u / (s_j * s_j)) * _p_u(u) * (h_j - kappa * _b0_b1_from_appendix_a(u, h_j, geom)[1]))

                fx_tot += q_j * area * x_d
                fz_tot += q_j * area * (-delta * (p_d + r_j * sqrt_pi * gamma_d))

            # Six unoccluded exterior facets via Eq. (18)
            for fac in proxy.facets:
                is_bus_top = abs(fac.centroid_body[2] - geom.bus_top_z_m) < 1e-9 and fac.normal_body[2] > 0.9
                is_arr_bot = abs(fac.centroid_body[2] - geom.array_offset_z_m) < 1e-9 and fac.normal_body[2] < -0.9
                if is_bus_top or is_arr_bot:
                    continue
                nx, ny, nz = fac.normal_body
                mu = nx * ca + nz * sa
                if abs(mu) <= 1e-12:
                    mu = 0.0
                ell = math.sqrt(max(0.0, 1.0 - mu * mu))
                cd, cl = sentman_diffuse(s_j, mu, alpha, tw, atm.temperature_k)
                if ell > 1e-12:
                    wx = (nx - mu * ca) / ell
                    wy = ny / ell
                    wz = (nz - mu * sa) / ell
                    fx_tot += q_j * fac.area_m2 * (-cd * ca - cl * wx)
                    fy_tot += q_j * fac.area_m2 * (-cl * wy)
                    fz_tot += q_j * fac.area_m2 * (-cd * sa - cl * wz)
                else:
                    fx_tot += q_j * fac.area_m2 * (-cd * ca)
                    fz_tot += q_j * fac.area_m2 * (-cd * sa)

        drag = -(fx_tot * ca + fz_tot * sa)
        lift = -fx_tot * sa + fz_tot * ca
        return (fx_tot, fy_tot, fz_tot), drag, lift

    compact_geom = ParallelCavityGeometry(
        bus_length_m=1.2, bus_width_m=1.0, bus_height_m=0.2, array_width_m=2.0, gap_m=0.6, mass_kg=120.0
    )
    warm_atm = CavityAtmosphereState(
        number_densities_m3={"O": 3.5e14, "N2": 4.0e13, "He": 1.5e13, "H": 2.0e11},
        temperature_k=1400.0,
        relative_speed_m_s=7350.0,
    )
    test_cases = [
        (starlink_like_cavity(), starlink_reference_atmosphere(), 0.0, 0.998, 300.0),
        (starlink_like_cavity(), starlink_reference_atmosphere(), 45.0, 0.998, 300.0),
        (starlink_like_cavity(), starlink_reference_atmosphere(), 90.0, 0.998, 300.0),
        (compact_geom, warm_atm, 30.0, 0.90, 300.0),
        (compact_geom, warm_atm, 45.0, 0.90, 300.0),
        (compact_geom, warm_atm, 90.0, 0.90, 300.0),
        (compact_geom, warm_atm, 135.0, 0.90, 300.0),
    ]
    for geom, atm, pitch, alpha, tw in test_cases:
        f_ms, d_ms, l_ms = _evaluate_manuscript_v3_pair(geom, atm, pitch, alpha, tw)
        ref = compute_parallel_cavity_forces(
            geometry=geom,
            atmosphere=atm,
            pitch_deg=pitch,
            method="v3_pair_kinetic",
            accommodation=alpha,
            wall_temperature_k=tw,
        )
        assert math.isclose(d_ms, ref.drag_n, rel_tol=1e-13, abs_tol=1e-16)
        assert math.isclose(l_ms, ref.lift_z_ram_n, rel_tol=1e-13, abs_tol=1e-16)
        for comp_ms, comp_ref in zip(f_ms, ref.body_force_n):
            assert math.isclose(comp_ms, comp_ref, rel_tol=1e-13, abs_tol=1e-16)


def test_bibliography_verification_receipt_and_staleness_guard(tmp_path: Path) -> None:
    """Verify Paper III's hash-bound bibliography receipt covers all 24/24 entries and
    that ANY post-verification bibliography edit (e.g. 'Yuxin Yang', copied emmert2022,
    or hijacked title) immediately invalidates the standalone release check.
    """
    import importlib.util

    spec = importlib.util.spec_from_file_location("verify_all_claims_mod", REPO / "verify_all_claims.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # 1. Live repository passes with 24/24 entries (20 DOI/arXiv + 4 substantiated non-DOI)
    summary = mod.verify_bibliography_binding(REPO)
    assert summary["total_entries"] == 24
    assert summary["verified_entries"] == 24
    assert summary["verified_doi_arxiv_entries"] == 20
    assert summary["verified_non_doi_entries"] == 4
    assert summary["unresolved_entries"] == 0

    # 2. Mutating the bibliography after verification MUST fail even on a standalone copy
    (tmp_path / "paper").mkdir()
    (tmp_path / "evidence").mkdir()
    orig_tex = (REPO / "paper/main.tex").read_text(encoding="utf-8")
    orig_rec = (REPO / "evidence/BIBLIOGRAPHY_VERIFICATION.json").read_text(encoding="utf-8")
    (tmp_path / "evidence/BIBLIOGRAPHY_VERIFICATION.json").write_text(orig_rec, encoding="utf-8")

    for label, mutated in (
        ("wrong_given_name", orig_tex.replace("Yosheph Yang", "Yuxin Yang")),
        ("copied_emmert2022", orig_tex.replace("D.~E. Siskind, D.~P. Drob, J.~M. Picone, M.~H.\n  Stevens", "D.~P. Drob, J.~M. Picone, D.~E. Siskind, M.~G.\n  Mlynczak")),
        ("hijacked_title", orig_tex.replace("An improved analytical method for rarefied aerothermodynamics", "Invented Study on Lunar Concrete")),
    ):
        assert mutated != orig_tex, f"mutation {label} did not alter text"
        (tmp_path / "paper/main.tex").write_text(mutated, encoding="utf-8")
        with pytest.raises(AssertionError, match="STALE_BIBLIOGRAPHY_RECEIPT"):
            mod.verify_bibliography_binding(tmp_path)


def test_verify_all_claims_passes() -> None:
    cp = subprocess.run([sys.executable, str(REPO / "verify_all_claims.py")], cwd=str(REPO), capture_output=True, text=True, check=True)
    assert "OVERALL: PASS" in cp.stdout
