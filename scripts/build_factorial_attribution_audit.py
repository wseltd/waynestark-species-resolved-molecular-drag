"""Rebuild the signed 2^3 attribution audit from the stored corner forces.

WHY THIS SCRIPT NOW EXISTS. `results/species_resolved_gsi/
factorial_attribution_audit.json` was written once, by hand, during an earlier
publication-preparation pass, and nothing regenerated it afterwards. It is a
DERIVED artefact - every field in it is arithmetic over the eight corner forces
in `density_composition_accommodation_factorial.csv` - so once the physics under
that CSV changed, the JSON silently described a superseded model. The drift was
caught by `tests/test_publication_reporting.py::test_the_recompute_and_the_audit
_agree`, which compares it against the independently recomputed review record;
they disagreed at 4.3e-7 relative after the leeward correction.

A committed derived file with no generator is a stale file waiting to happen.
This script is the generator.

IT COMPUTES NO PHYSICS. It reads the eight stored corner forces and does Yates
arithmetic on them. Running it cannot change a force; it can only make the
audit agree with the forces that are already stored.
"""

from __future__ import annotations

import csv
import json
import math
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
GSI = REPO_ROOT / "results" / "species_resolved_gsi"
SOURCE = GSI / "density_composition_accommodation_factorial.csv"
TARGET = GSI / "factorial_attribution_audit.json"

#: Yates +/-1 coding. "storm" is the +1 level of every axis.
_AXES = ("density", "composition", "accommodation")
_LETTER = {"density": "D", "composition": "C", "accommodation": "A"}


def main() -> int:
    rows = list(csv.DictReader(SOURCE.open()))
    if len(rows) != 8:
        raise SystemExit(f"expected 8 corners in {SOURCE}, found {len(rows)}")

    forces: dict[tuple[int, int, int], float] = {}
    for row in rows:
        key = tuple(1 if row[axis] == "storm" else 0 for axis in _AXES)
        forces[key] = float(row["drag_force_n"])  # type: ignore[index]
    if len(forces) != 8:
        raise SystemExit("the eight corners are not distinct")

    def sign(level: int) -> int:
        return 1 if level else -1

    def effect(*axes: int) -> float:
        """Yates effect: (1/4) * signed sum over the eight corners.

        SUMMED WITH math.fsum, which is exact. A sequential `total += ...`
        loop over these eight corners is not: the corner forces are of order
        0.15 N and the two-way and three-way effects are four to nine orders
        smaller, so the sum cancels away most of its own significance and the
        rounding of each partial sum survives into the answer. External review
        re-derived the effects independently and found two that disagreed with
        the stored values - C by 1.6e-13 and DC by 2.5e-12 relative, about
        1.4e-17 N absolute. Checked against exact rational arithmetic over the
        same stored corner values, fsum reproduces every effect exactly and the
        sequential loop does not.

        WHAT THIS IS NOT. It is not a correction to the physics, and exactness
        here is exactness for the STORED double-precision corner forces, not
        for the real force or the real atmosphere. No printed share changes:
        the affected terms are below every reported digit.
        """
        return math.fsum(
            value * math.prod(sign(key[axis]) for axis in axes)
            for key, value in forces.items()
        ) / 4.0

    effects = {
        "D": effect(0),
        "C": effect(1),
        "A": effect(2),
        "DC": effect(0, 1),
        "DA": effect(0, 2),
        "CA": effect(1, 2),
        "DCA": effect(0, 1, 2),
    }

    # delta_F comes from the two OPPOSITE CORNERS, independently of the effects,
    # so that the reconstruction below is a check and not a tautology.
    delta_f = forces[(1, 1, 1)] - forces[(0, 0, 0)]
    reconstruction = effects["D"] + effects["C"] + effects["A"] + effects["DCA"]
    residual = reconstruction - delta_f

    payload = {
        "convention": (
            "Yates +/-1 effects coding; effect = mean(F|+1) - mean(F|-1) = "
            "(1/4) * signed sum over the eight corners"
        ),
        "corner_forces_n": {
            f"D{'+1' if d else '-1'}_C{'+1' if c else '-1'}_A{'+1' if a else '-1'}": v
            for (d, c, a), v in sorted(forces.items(), reverse=True)
        },
        "delta_F_definition": (
            "F(storm,storm,storm) - F(quiet,quiet,quiet), computed from the two "
            "stored corner forces, NOT from the sum of shares"
        ),
        "delta_F_n": delta_f,
        "effects_n": effects,
        "grand_mean_n": sum(forces.values()) / 8.0,
        "mains_only_note": (
            "D+C+A alone is NOT exactly 100 % of delta_F; it exceeds it by "
            "-DCA/delta_F"
        ),
        "mains_only_share": (effects["D"] + effects["C"] + effects["A"]) / delta_f,
        "reconstruction_identity": (
            "delta_F = D + C + A + DCA exactly; two-way terms cancel because "
            "x_i*x_j = +1 at both opposite corners"
        ),
        "reconstruction_n": reconstruction,
        "reconstruction_relative_residual": abs(residual) / abs(delta_f),
        "reconstruction_residual_n": residual,
        "reconstruction_tolerance_relative": 1e-12,
        "signed_shares_of_delta_F": {k: v / delta_f for k, v in effects.items()},
        "status": (
            "MODEL COUNTERFACTUAL ATTRIBUTION, not measured causal fractions "
            "for the actual satellites"
        ),
    }

    if payload["reconstruction_relative_residual"] > 1e-12:
        raise SystemExit(
            f"REFUSING TO WRITE: the identity delta_F = D + C + A + DCA closes "
            f"only to {payload['reconstruction_relative_residual']:.3e}, past "
            f"the 1e-12 tolerance. Either the stored corners are inconsistent "
            f"or the coding is wrong; both are worth stopping for."
        )

    TARGET.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"wrote {TARGET.relative_to(REPO_ROOT)}")
    print(f"  delta_F = {delta_f:.12e} N")
    print(f"  shares  D {payload['signed_shares_of_delta_F']['D']:+.9f}"
          f"  C {payload['signed_shares_of_delta_F']['C']:+.9f}"
          f"  A {payload['signed_shares_of_delta_F']['A']:+.3e}")
    print(f"  identity closes to {payload['reconstruction_relative_residual']:.3e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
