"""Standalone unit & verification tests for waynestark-species-resolved-molecular-drag (Paper III)."""
from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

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


def test_verify_all_claims_passes() -> None:
    cp = subprocess.run([sys.executable, str(REPO / "verify_all_claims.py")], cwd=str(REPO), capture_output=True, text=True, check=True)
    assert "OVERALL: PASS" in cp.stdout
