# waynestark-species-resolved-molecular-drag

Standalone open-source reproducibility repository for **Paper III**:

> **Species-Resolved Free-Molecular Forces on a Faceted Spacecraft Proxy: Incidence, Cavity Shadowing and Surface Sensitivities**  
> Onur A. W. Aydogan — Waynestark Enterprises Limited  
> Release: `v1.2.0` (archival Zenodo DOI assigned upon public release via GitHub–Zenodo integration; see `CITATION.cff`)

## Scope
This repository isolates the molecular physics, gas–surface interaction kernels, kinetic cavity shadowing, and deterministic/Monte Carlo occlusion quadrature of Paper III:
- Compiled compact two-column manuscript PDF (8 pages) and LaTeX source ([`paper/Paper3_Species_Resolved_Free_Molecular_Forces.pdf`](paper/Paper3_Species_Resolved_Free_Molecular_Forces.pdf), `paper/main.tex`, `paper/main.bbl`, `paper/figures/factorial_decomposition.pdf`).
- Companion Supplementary Material PDF (3 pages) and LaTeX source ([`paper/Paper3_Supplementary_Material.pdf`](paper/Paper3_Supplementary_Material.pdf), `paper/supplement.tex`), archiving the complete coded Walker–Mehta–Koller CLL species constants, specular-endpoint residual checks, and full six-part quadrature / 5D Monte Carlo verification audit.
- Shared Apache-2.0 aerodynamic kernel, geometry, and quadrature library (`src/thermosphere_consequence/`, byte-identical kernel provenance pinned in `KERNEL_PROVENANCE.json` against baseline `08c8b86` and commit `882e68f0eb8d`).
- Deterministic diagnostic & sensitivity scripts (`scripts/`).
- Frozen derived scientific evidence (`evidence/`, `results/species_resolved_gsi/`), preserving archived numerical records and SHA-256 digests untouched.
- Independent offline + live verification suite (`verify_all_claims.py`, `tests/test_standalone_paper3.py`) and clean-install receipt (`CLEAN_INSTALL_RECEIPT.json`).

## Quick Start (Offline Clean Install & Verification)
```bash
python3 -m venv .venv && . .venv/bin/activate
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
pip install -r requirements.portable.txt
pip install --no-deps -e .
python verify_all_claims.py
pytest -q
```

## External Data & Licensed Models (Not Redistributed)
- **GFZ Potsdam Kp/ap (CC BY 4.0) & CelesTrak F10.7:** retrieved via `python scripts/fetch_drivers.py` and pinned in `evidence/DATA_MANIFEST_PAPER3.json`.
- **Official NRLMSIS 2.0 & 2.1 Fortran packages:** governed by U.S. Naval Research Laboratory academic/non-commercial research licences (US Patent 10,641,925) and NOT redistributed here. Obtain directly from `https://map.nrl.navy.mil/map/pub/nrl/NRLMSIS/`, verify digests against `third_party/nrlmsis_asset_manifest.yaml`, and build local drivers via `bash scripts/build_nrlmsis2_driver.sh 2.1`.

## Scientific Limitations
- The eight-facet flat-panel-plus-bus geometry is a public-data proxy (`2.8×1.4×0.2 m` bus, `8.0×2.8 m` array at `z = +1.0 m`, `m = 297 kg`), not proprietary spacecraft CAD.
- Secondary inter-panel molecular reflections inside concave cavities are not modelled; single-impact free-streaming occlusion (parallel-plate kinetic cavity shadowing and full eight-facet polyhedral occlusion) is evaluated directly.
- Walker–Mehta–Koller CLL sensitivity (`-36.1%` to `+6.8%`) is an empirical DSMC-fitted model evaluated on a deterministic nine-point grid, not a validated uncertainty distribution.

## Acknowledgements & Licence
- Original code and documentation: Apache License 2.0 (`LICENSE`, `NOTICE`).
- The author thanks the U.S. Naval Research Laboratory Technology Transfer and Patent Offices for written confirmation permitting open, non-commercial scientific research use of NRLMSIS 2.0 and 2.1 under their academic research licences; MSIS® is a registered trademark of the U.S. Government.
