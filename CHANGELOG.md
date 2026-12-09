# Changelog

All prior release tags (`v1.0.0`, `v1.2.0`) are preserved unchanged as reproducibility references.

## v1.3.1 (2026-12-09)
- **HTTP startup, typed OpenAPI schemas, strict validation, and optional extras (`api/app.py`, `api/models.py`, `aerodynamics/parallel_cavity.py`, `pyproject.toml`, `README.md`, `tests/test_standalone_paper3.py`):**
  - Fixed FastAPI application startup on `@app.post("/cavity-force", response_model=ObjectEnvelope, responses={422: ...})` with typed frozen `extra="forbid"` Pydantic request/response models (`CavityForceRequest`, `CavityGeometryRequest`, `CavityAtmosphereRequest`, `CavityUnsupportedResponse`) so `create_app()` builds cleanly and `/openapi.json` publishes complete schemas.
  - Hardened `evaluate_parallel_cavity_request()` across Python, CLI, and HTTP to reject unknown/misspelled fields and mismatched `geometry.array_length_m != bus_length_m` explicitly with `status: "unsupported_input"` (HTTP `422`, CLI exit `2`) instead of silently substituting `bus_length_m`.
  - Declared `[project.optional-dependencies]` `api` and `all` extras alongside `test`, updated Quick Start instructions in `README.md`, and added live HTTP startup, OpenAPI, parity, and invalid-input regression tests to `tests/test_standalone_paper3.py`.
- **Pilot reporting corrections (`paper/main.tex` §5.4, `paper/supplement.tex` §S3, `scripts/run_cavity_transferability_pilot.py`, `evidence/cavity_transferability_pilot.json` summary reaggregation):**
  - Reported both the declared `<= 3.5` Monte Carlo SE acceptance criterion (all 27 drag and 15 nonzero-lift comparisons pass) and exact individual 95% Student-$t$ ($\mathrm{df}=15$) interval coverage (`25/27` drag, `13/15` nonzero lift, `12` symmetry-zero-lift cases excluded), removing the unsubstantiated `"zero systematic bias"` wording.
  - Replaced the unmatched `~40x` timing ratio (36 vs 27 cases) with the strictly matched 27-case timing ratio (`3.73 ms` vs `134.1 ms`, **`~36x`**, median per-case `37.1x`) at the fixed `1.05e6`-particle-per-face budget (reaggregated directly from the unchanged 36 stored case records).
  - Replaced `"pre-registered"` with `"documented bounded pilot protocol"` and explicitly scoped the pure-O stress sweep (`s=2.5` implies `~8660 K`), illustrative caller-supplied 350 km mixture, and proxy-scoped `<= 0.144%` `V3-full` increment.
- **ADBSat validation phrasing (`paper/main.tex` §2.1):** Clarified that ADBSat compares against `dsmcFoam` and published analytical/numerical drag calculations for five spacecraft geometries with a recommended `3%` error interval within its applicable regime.
- **Frozen Paper III force evidence unchanged:** `evidence/referee_revision_diagnostics.json`, `results/species_resolved_gsi/`, and all 36 pilot `cases` records are numerically identical to `v1.3.0`.

## v1.3.0 (2026-12-09)
- **Usable shared parallel-cavity solver:** Added `src/thermosphere_consequence/aerodynamics/parallel_cavity.py` exposing `compute_parallel_cavity_forces` and `evaluate_parallel_cavity_request` across Python, CLI (`thermosphere-consequence cavity-force`), and HTTP (`POST /cavity-force`; legacy scalar `POST /drag` preserved with explicit caveat). Fixed a missing optional `cli.reproduce` import in `cli/main.py` so the CLI executes cleanly standalone. Added runnable supplied-atmosphere examples (`examples/reference_starlink_proxy.json`, `examples/compact_deep_cavity.json`) and orbit-propagator coupling documentation in `README.md`.
- **Bounded transferability follow-up pilot:** Added pre-registered 36-case pilot (`scripts/run_cavity_transferability_pilot.py` -> `evidence/cavity_transferability_pilot.json`) comparing `V2`, `V3-pair`, and an independently implemented 5D shifted-Maxwellian particle ray-tracing Monte Carlo solver across a second compact cavity geometry (`compact_deep_cavity`) and matched `starlink_like_proxy` controls, archived in Supplementary Material Section S3 / Table S3 and verified by `verify_all_claims.py`.
- **Manuscript framing and scientific clarifications:** Reorganised abstract and introduction around when exposure, thermal velocities, and surface scattering materially alter forces; made `V2` vs `V3-pair` comparison explicit; added passage-backed comparison with ADBSat (`arXiv:2104.05543v2`, `arXiv:2110.06118v2`, `shadowAnaly.m`); framed `N2+O` (`94.60%` mass vs `94.62%` drag) as species-budget consistency; disambiguated the `0.140%` temporal ratio width across `145 hourly samples spanning 144 hours` from the `-0.144%` `V3-full` geometric occlusion increment; stated explicit parameter provenance and scope of "exact"; explained measurements needed to identify actual-surface CLL parameters.
- **Frozen Paper III numerical evidence:** `evidence/referee_revision_diagnostics.json` and `results/species_resolved_gsi/` are byte-identical to `v1.2.0`.

## v1.2.0 (2026-12-01)
- Reformatted manuscript to compact two-column journal layout (`paper/Paper3_Species_Resolved_Free_Molecular_Forces.pdf`) and moved coded CLL constants and six-part quadrature/MC audit into companion `paper/Paper3_Supplementary_Material.pdf`.

## v1.0.0 (2026-11-25)
- Initial standalone reproducibility release for Paper III.
