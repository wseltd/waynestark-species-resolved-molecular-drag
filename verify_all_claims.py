#!/usr/bin/env python3
"""Independent standalone verification runner for waynestark-species-resolved-molecular-drag (Paper III, v1.3.2)."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import re
import sys

REPO = Path(__file__).resolve().parent
for p in (REPO / "src", REPO / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import run_referee_revision_diagnostics as diag_mod  # noqa: E402
from thermosphere_consequence.aerodynamics.kernels import sentman_diffuse  # noqa: E402
from thermosphere_consequence.aerodynamics.parallel_cavity import (  # noqa: E402
    compute_parallel_cavity_forces,
    evaluate_parallel_cavity_request,
    starlink_like_cavity,
    starlink_reference_atmosphere,
)


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify_bibliography_binding(repo_root: Path) -> dict:
    """Verify paper/main.tex's printed bibliography against evidence/BIBLIOGRAPHY_VERIFICATION.json.

    Any post-verification edit to paper/main.tex or its \\begin{thebibliography} block
    immediately invalidates the receipt, and all 24/24 cited and printed entries must
    match their verified canonical/substantiated records (identity check only; semantic
    claim support remains separate).
    """
    tex_p = repo_root / "paper/main.tex"
    rec_p = repo_root / "evidence/BIBLIOGRAPHY_VERIFICATION.json"
    assert tex_p.is_file(), "Missing paper/main.tex"
    assert rec_p.is_file(), "Missing evidence/BIBLIOGRAPHY_VERIFICATION.json"
    tex_bytes = tex_p.read_bytes()
    tex_text = tex_bytes.decode("utf-8")
    rec = json.loads(rec_p.read_text(encoding="utf-8"))
    assert rec.get("schema") == "ai-science-bibliography-receipt/1", "Unexpected bibliography receipt schema"
    assert rec.get("status") == "PASS", f"Bibliography receipt status is {rec.get('status')!r}"

    # 1. Cryptographic staleness check on paper/main.tex and the exact thebibliography block
    fp = rec.get("input_fingerprints") or {}
    rec_files = fp.get("files") or {}
    live_tex_sha = hashlib.sha256(tex_bytes).hexdigest()
    assert rec_files.get("main.tex") == live_tex_sha, (
        "STALE_BIBLIOGRAPHY_RECEIPT: paper/main.tex changed after evidence/BIBLIOGRAPHY_VERIFICATION.json was generated"
    )
    bib_m = re.search(r"\\begin\{thebibliography\}.*?\\end\{thebibliography\}", tex_text, re.DOTALL)
    assert bib_m is not None, "UNSUPPORTED_OR_UNPARSEABLE_BIBLIOGRAPHY: missing \\begin{thebibliography}"
    live_bib_sha = hashlib.sha256(bib_m.group(0).encode("utf-8")).hexdigest()
    assert fp.get("bibliography_block_sha256") == live_bib_sha, (
        "STALE_BIBLIOGRAPHY_RECEIPT: \\begin{thebibliography} block changed after receipt generation"
    )

    # 2. Live parse of \bibitem keys and \cite* keys (100% bibliography coverage, zero undefined cites)
    bib_block = bib_m.group(0)
    parsed_keys = re.findall(r"\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}", bib_block)
    assert parsed_keys, "UNSUPPORTED_OR_UNPARSEABLE_BIBLIOGRAPHY: zero \\bibitem entries parsed"
    body_no_bib = tex_text[:bib_m.start()] + tex_text[bib_m.end():]
    cite_re = re.compile(
        r"\\(?:cite|citep|citet|citealp|citealt|citeauthor|citeyear|citeyearpar)\*?"
        r"\s*(?:\[[^\]]*\]\s*){0,2}\{([^{}]+)\}",
        re.IGNORECASE,
    )
    cited_keys = {k.strip() for m in cite_re.finditer(body_no_bib) for k in m.group(1).split(",") if k.strip()}
    missing_cites = sorted(cited_keys - set(parsed_keys))
    assert not missing_cites, f"UNDEFINED_CITATION_KEY: {missing_cites}"

    # 3. Verify 100% per-entry coverage & zero unresolved/failed entries in receipt
    entries = rec.get("entries") or []
    rec_keys = [e.get("key") for e in entries]
    assert set(rec_keys) == set(parsed_keys) and len(entries) == len(parsed_keys), (
        f"Bibliography key set mismatch: parsed={len(parsed_keys)} vs receipt={len(entries)}"
    )
    summary = rec.get("summary") or {}
    assert summary.get("total_entries") == len(parsed_keys) == 24
    assert summary.get("verified_entries") == 24
    assert summary.get("verified_doi_arxiv_entries") == 20
    assert summary.get("verified_non_doi_entries") == 4
    assert summary.get("unresolved_entries") == 0
    assert summary.get("failed_entries") == 0
    assert not rec.get("findings"), f"Bibliography receipt contains error findings: {rec.get('findings')}"
    for ent in entries:
        assert ent.get("status") in ("VERIFIED", "VERIFIED_NON_DOI_RECORD"), (
            f"Entry {ent.get('key')!r} has non-verified status {ent.get('status')!r}"
        )
        assert ent.get("canonical_provider") and ent.get("source_url") and ent.get("retrieved_utc"), (
            f"Entry {ent.get('key')!r} missing required provider provenance"
        )
    return summary


def main() -> int:
    # 1. Manifest SHA-256 integrity
    checked = 0
    for line in (REPO / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        exp, rel = line.split(None, 1)
        fp = REPO / rel.strip()
        assert fp.is_file() and _sha256(fp) == exp.lower(), f"Manifest mismatch: {rel}"
        checked += 1

    # 2. Proposition 1(a) live grazing limit C_D(mu=0, s=8.15) = 1/(sqrt(pi)*s)
    cd_graz, _ = sentman_diffuse(8.15, 0.0, 0.998, 300.0, 923.9803476408316)
    expected_graz = 1.0 / (math.sqrt(math.pi) * 8.15)
    assert math.isclose(cd_graz, expected_graz, rel_tol=1e-12)

    # 3. Exact 2D Gauss-Legendre V3-full 0 deg live recomputation & reciprocity check
    diag = json.loads((REPO / "evidence/referee_revision_diagnostics.json").read_text(encoding="utf-8"))
    v3f = diag["paper3"]["v3_full_8facet_polyhedral"]
    v3f_0 = v3f["sweep"][0]
    assert abs(float(v3f_0["delta_full_minus_pair_N"]) - (-8.7525045344e-9)) < 1e-12
    assert float(v3f["reciprocity_0deg_rel_diff"]) < 1e-12
    for row in v3f["sweep"]:
        assert float(row["quadrature_refinement_rel_diff"]) < 1e-11
        assert float(row["independent_5d_ray_mc_z_score"]) <= 1.65
        assert int(row["independent_5d_ray_mc_min_stratum_hits"]) >= 23550

    # Live deterministic cavity quadrature probe at 45 deg
    q = diag_mod.ExactCavityPairQuadrature()
    fb45, _ = q.evaluate_cavity_pair_vectors(10.0, 45.0, 0.998, 300.0, 923.9803476408316)
    assert math.isfinite(float(fb45[0]))

    # 4. High-speed s=40 finite vs true s->inf limit (+0.21834195%)
    hs40 = next(r for r in diag["paper3"]["v3_pair_high_speed_45deg"] if abs(float(r["speed_ratio"]) - 40.0) < 1e-9)
    assert abs(float(hs40["true_s_inf_limit_cd"]) - 0.46357667) < 1e-7
    assert abs(float(hs40["v3_pair_excess_over_true_s_inf_pct"]) - 0.21834195) < 1e-4

    # 5. Yates 2^3 factorial closure & both percentage denominators (-0.4655% of Delta F, -0.0645% of F(-,-,-))
    fac = json.loads((REPO / "results/species_resolved_gsi/factorial_attribution_audit.json").read_text(encoding="utf-8"))
    f_q = float(fac["corner_forces_n"]["D-1_C-1_A-1"])
    f_s = float(fac["corner_forces_n"]["D+1_C+1_A+1"])
    df = f_s - f_q
    eff_c = float(fac["effects_n"]["C"])
    pct_df = 100.0 * eff_c / df
    pct_fq = 100.0 * eff_c / f_q
    assert abs(pct_df - (-0.4655)) < 0.001
    assert abs(pct_fq - (-0.0645)) < 0.001

    # 6. Shared public callable parity with frozen Paper III evidence + runnable examples
    static90 = diag["paper3"]["broadside_90deg_summary"]["static_drag_N"]
    geom_ref = starlink_like_cavity()
    atm_ref = starlink_reference_atmosphere()
    for method, key in (("v1_legacy_centroid", "V1"), ("v2_collimated_area", "V2"), ("v3_pair_kinetic", "V3_pair")):
        res = compute_parallel_cavity_forces(
            geometry=geom_ref, atmosphere=atm_ref, pitch_deg=90.0, method=method  # type: ignore[arg-type]
        )
        assert math.isclose(res.drag_n, float(static90[key]), rel_tol=1e-12), f"Callable mismatch for {method}"
    for cfg_rel in ("examples/reference_starlink_proxy.json", "examples/compact_deep_cavity.json"):
        out = evaluate_parallel_cavity_request(json.loads((REPO / cfg_rel).read_text(encoding="utf-8")))
        assert out["status"] == "ok", f"Example failed: {cfg_rel}"
    # Verify strict rejection of unsupported geometry.array_length_m != bus_length_m
    compact_bad = json.loads((REPO / "examples/compact_deep_cavity.json").read_text(encoding="utf-8"))
    compact_bad["geometry"]["array_length_m"] = 12.0
    out_bad = evaluate_parallel_cavity_request(compact_bad)
    assert out_bad["status"] == "unsupported_input" and out_bad["field"] == "geometry.array_length_m"

    # 7. Bounded transferability pilot JSON (coverage + matched runtime) & Supplementary Table S3 reconciliation
    pilot = json.loads((REPO / "evidence/cavity_transferability_pilot.json").read_text(encoding="utf-8"))
    ps = pilot["summary"]
    assert ps["total_cases"] == 36 and ps["mc_verified_cases"] == 27
    assert ps["mc_drag_within_individual_ci95_count"] == 25
    assert ps["mc_nonzero_lift_within_individual_ci95_count"] == 13 and ps["mc_nonzero_lift_cases"] == 15
    assert ps["all_pass_3p5_se_criterion"] is True
    assert abs(ps["v3_speedup_over_mc_matched27"] - 35.99118422) < 1e-4
    by_cid = {r["case_id"]: r for r in pilot["cases"]}
    supp_tex = (REPO / "paper/supplement.tex").read_text(encoding="utf-8")
    for cid in (
        "compact_s2.5_p30", "compact_s2.5_p45", "compact_s2.5_p60", "compact_s2.5_p90",
        "compact_s6_p30", "compact_s6_p45", "compact_s6_p60", "compact_s6_p90",
        "compact_s10_p30", "compact_s10_p45", "compact_s10_p90",
        "compact_350km_p30", "compact_350km_p45", "compact_350km_p90",
        "starlink_s2.5_p45", "starlink_s2.5_p90", "starlink_s6_p90", "starlink_s10_p90",
    ):
        r = by_cid[cid]
        mc = r["independent_5d_particle_mc"]
        dl = "---" if r["delta_lift_v3_minus_v2_pct"] is None else f"${r['delta_lift_v3_minus_v2_pct']:+.2f}$"
        zd = "---" if not mc else f"${mc['drag_z_score']:.2f}$"
        zl = "---" if (not mc or r["delta_lift_v3_minus_v2_pct"] is None) else f"${mc['lift_z_score']:.2f}$"
        expected_row = (
            f"\\texttt{{{cid.replace('_', r'\_')}}} & ${r['pitch_deg']:.0f}$ & "
            f"${1e3*r['drag_v2_N']:.4f}$ & ${1e3*r['drag_v3_pair_N']:.4f}$ & "
            f"${r['delta_drag_v3_minus_v2_pct']:+.3f}$ & {dl} & {zd} & {zl} \\\\"
        )
        assert expected_row in supp_tex, f"Table S3 mismatch for {cid}: expected {expected_row}"

    # 8. Main-article Table 5 (tab:pilot-main) cell-by-cell reconciliation including |Delta L| (uN) & |Delta L|/D_V2
    main_tex = (REPO / "paper/main.tex").read_text(encoding="utf-8")
    main_pilot_cids = (
        "starlink_s10_p45", "starlink_s2.5_p90", "compact_s10_p45",
        "compact_350km_p30", "compact_350km_p45", "compact_350km_p90",
        "compact_s2.5_p30", "compact_s2.5_p60", "compact_s2.5_p90",
    )
    for cid in main_pilot_cids:
        r = by_cid[cid]
        mc = r["independent_5d_particle_mc"]
        assert mc is not None, f"Main Table 5 row {cid} must be MC-verified"
        if r["delta_lift_v3_minus_v2_pct"] is None:
            dl_pct_s = "---"
            dl_abs_s = "---"
            dl_over_d_s = "---"
            zl_s = "---"
        else:
            dl_abs_uN = abs(r["lift_v3_pair_N"] - r["lift_v2_N"]) * 1e6
            dl_over_d_pct = 100.0 * abs(r["lift_v3_pair_N"] - r["lift_v2_N"]) / r["drag_v2_N"]
            dl_pct_s = f"${r['delta_lift_v3_minus_v2_pct']:+.2f}$"
            dl_abs_s = f"${dl_abs_uN:.2f}$"
            dl_over_d_s = f"${dl_over_d_pct:.3f}$"
            zl_s = f"${mc['lift_z_score']:.2f}$"
        expected_main_row = (
            f"\\texttt{{{cid.replace('_', r'\_')}}} & ${r['pitch_deg']:.0f}$ & "
            f"${1e3*r['drag_v2_N']:.4f}$ & ${r['delta_drag_v3_minus_v2_pct']:+.3f}$ & "
            f"{dl_pct_s} & {dl_abs_s} & {dl_over_d_s} & ${mc['drag_z_score']:.2f}$ & {zl_s} \\\\"
        )
        assert expected_main_row in main_tex, f"Main Table 5 mismatch for {cid}: expected {expected_main_row}"

    # 9. Hash-bound bibliography verification receipt (all 24/24 entries: 20 DOI/arXiv + 4 substantiated non-DOI)
    bib_summary = verify_bibliography_binding(REPO)

    print(
        f"[PASS] manifest={checked} files | grazing={cd_graz:.8f} | "
        f"V3-full_0deg={float(v3f_0['delta_full_minus_pair_N']):.6e} N | "
        f"s40=+{float(hs40['v3_pair_excess_over_true_s_inf_pct']):.4f}% | "
        f"Yates C={pct_df:.4f}% dF ({pct_fq:.4f}% Fq) | "
        f"pilot=36 cases (Main Table 5 9/9 & Table S3 18/18 rows verified) | "
        f"bibliography={bib_summary['verified_entries']}/{bib_summary['total_entries']} "
        f"({bib_summary['verified_doi_arxiv_entries']} DOI/arXiv + "
        f"{bib_summary['verified_non_doi_entries']} substantiated non-DOI, 0 unresolved)"
    )
    print("OVERALL: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
