# Changelog

All prior release tags (`v1.0.0`, `v1.2.0`) are preserved unchanged as reproducibility references.

## v1.3.0 (2026-12-09)
- **Usable shared parallel-cavity solver:** Added `src/thermosphere_consequence/aerodynamics/parallel_cavity.py` exposing `compute_parallel_cavity_forces` and `evaluate_parallel_cavity_request` across Python, CLI (`thermosphere-consequence cavity-force`), and HTTP (`POST /cavity-force`; legacy scalar `POST /drag` preserved with explicit caveat). Fixed a missing optional `cli.reproduce` import in `cli/main.py` so the CLI executes cleanly standalone. Added runnable supplied-atmosphere examples (`examples/reference_starlink_proxy.json`, `examples/compact_deep_cavity.json`) and orbit-propagator coupling documentation in `README.md`.
- **Bounded transferability follow-up pilot:** Added pre-registered 36-case pilot (`scripts/run_cavity_transferability_pilot.py` -> `evidence/cavity_transferability_pilot.json`) comparing `V2`, `V3-pair`, and an independently implemented 5D shifted-Maxwellian particle ray-tracing Monte Carlo solver across a second compact cavity geometry (`compact_deep_cavity`) and matched `starlink_like_proxy` controls, archived in Supplementary Material Section S3 / Table S3 and verified by `verify_all_claims.py`.
- **Manuscript framing and scientific clarifications:** Reorganised abstract and introduction around when exposure, thermal velocities, and surface scattering materially alter forces; made `V2` vs `V3-pair` comparison explicit; added passage-backed comparison with ADBSat (`arXiv:2104.05543v2`, `arXiv:2110.06118v2`, `shadowAnaly.m`); framed `N2+O` (`94.60%` mass vs `94.62%` drag) as species-budget consistency; disambiguated the `0.140%` temporal ratio width across `145 hourly samples spanning 144 hours` from the `-0.144%` `V3-full` geometric occlusion increment; stated explicit parameter provenance and scope of "exact"; explained measurements needed to identify actual-surface CLL parameters.
- **Frozen Paper III numerical evidence:** `evidence/referee_revision_diagnostics.json` and `results/species_resolved_gsi/` are byte-identical to `v1.2.0`.

## v1.2.0 (2026-12-01)
- Reformatted manuscript to compact two-column journal layout (`paper/Paper3_Species_Resolved_Free_Molecular_Forces.pdf`) and moved coded CLL constants and six-part quadrature/MC audit into companion `paper/Paper3_Supplementary_Material.pdf`.

## v1.0.0 (2026-11-25)
- Initial standalone reproducibility release for Paper III.
