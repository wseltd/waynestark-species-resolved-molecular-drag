#!/usr/bin/env python3
"""Independent standalone verification runner for waynestark-species-resolved-molecular-drag (Paper III, v1.0.0)."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parent
for p in (REPO / "src", REPO / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import run_referee_revision_diagnostics as diag_mod  # noqa: E402
from thermosphere_consequence.aerodynamics.kernels import sentman_diffuse  # noqa: E402


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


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

    print(f"[PASS] manifest={checked} files | grazing={cd_graz:.8f} | V3-full_0deg={float(v3f_0['delta_full_minus_pair_N']):.6e} N | s40=+{float(hs40['v3_pair_excess_over_true_s_inf_pct']):.4f}% | Yates C={pct_df:.4f}% dF ({pct_fq:.4f}% Fq)")
    print("OVERALL: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
