# waynestark-species-resolved-molecular-drag

Standalone open-source reproducibility and solver repository for **Paper III**:

> **Species-Resolved Free-Molecular Forces on a Faceted Spacecraft Proxy: Incidence, Cavity Shadowing and Surface Sensitivities**  
> Onur A. W. Aydogan — Waynestark Enterprises Limited  
> Release: `v1.3.2` (prior tags `v1.0.0` and `v1.2.0` preserved; see `CHANGELOG.md` and `CITATION.cff`)

## What This Repository Provides
- **Compiled Manuscript & Companion Supplement:**
  - Compact two-column manuscript PDF and source ([`paper/Paper3_Species_Resolved_Free_Molecular_Forces.pdf`](paper/Paper3_Species_Resolved_Free_Molecular_Forces.pdf), `paper/main.tex`, `paper/figures/factorial_decomposition.pdf`), including the self-contained 1D rectangular cavity reduction (Section 4.4 and Appendix A), prior-art comparison (Jin et al. 2015, Hart et al. 2018, HACS, ADBSat), and selected MC-verified pilot results with drag-normalised lift shifts (Table 5).
  - Companion Supplementary Material PDF and source ([`paper/Paper3_Supplementary_Material.pdf`](paper/Paper3_Supplementary_Material.pdf), `paper/supplement.tex`), archiving the coded Walker–Mehta–Koller CLL species constants, specular-endpoint residual checks, full six-part quadrature/5D Monte Carlo verification audit, and the expanded parallel-cavity transferability pilot table (Table S3).
- **Documented, Shared Parallel-Cavity Kinetic Force Solver (`v1.3.2`):**
  - One shared implementation (`src/thermosphere_consequence/aerodynamics/parallel_cavity.py`) backing the Python API (`compute_parallel_cavity_forces`, `evaluate_parallel_cavity_request`), the CLI (`thermosphere-consequence cavity-force`), and the optional HTTP API (`POST /cavity-force`, with typed OpenAPI schemas and strict `extra="forbid"` validation).
  - Explicit method selection: corrected kinetic cavity quadrature (`v3_pair_kinetic`, default), continuous collimated exposed-area baseline (`v2_collimated_area`), and explicit legacy reproduction mode (`v1_legacy_centroid`).
  - Zero atmosphere-package dependency when using caller-supplied species densities and temperature.
- **Frozen Paper III Evidence & Bounded Transferability Pilot:**
  - Frozen Paper III evidence (`evidence/referee_revision_diagnostics.json`, `results/species_resolved_gsi/`) preserved unchanged.
  - Documented bounded 36-case transferability follow-up (`scripts/run_cavity_transferability_pilot.py` -> `evidence/cavity_transferability_pilot.json`) comparing `V2`, `V3-pair`, and a separately implemented 5D shifted-Maxwellian particle ray-tracing Monte Carlo solver across a second compact cavity geometry (`25/27` drag and `13/15` nonzero-lift comparisons within individual 95% Student-$t$ intervals, all passing the `3.5`-SE acceptance criterion; `~36x` matched 27-case CPU speedup at the fixed `1.05e6`-particle/face budget).
- **Verification Suite:** `verify_all_claims.py`, `tests/test_standalone_paper3.py`, and `MANIFEST.sha256`.

## Quick Start (Clean Install & Verification)

### Core Python & CLI + Tests
```bash
python3 -m venv .venv && . .venv/bin/activate
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
pip install -r requirements.portable.txt
pip install -e ".[test]"
python verify_all_claims.py
pytest -q
```

### Optional HTTP API (`POST /cavity-force`, OpenAPI `/openapi.json`)
HTTP dependencies (`fastapi`, `uvicorn`, `httpx`) are optional so Python/CLI-only users do not require a web stack. Install with the `api` extra to run the offline HTTP server or HTTP parity tests:
```bash
pip install -e ".[api,test]"
pytest -q
uvicorn thermosphere_consequence.api.app:create_app --factory --host 127.0.0.1 --port 8000
```

## Using the Corrected Parallel-Cavity Force Calculation

### Supported Geometry, Flow, Attitude and Surface Scope
- **Geometry family (`ParallelCavityGeometry`):** Centred parallel rectangular bus (`[-L_x/2, L_x/2] x [-W_b/2, W_b/2] x [-H_b/2, H_b/2]`) plus zero-thickness planar array at `z_arr = H_b/2 + gap_m` spanning `[-L_x/2, L_x/2] x [-W_a/2, W_a/2]`, requiring finite `bus_length_m > 0`, `array_width_m >= bus_width_m > 0`, `bus_height_m > 0`, and `gap_m > 0`.
- **Attitude & flow convention:** Pitch `pitch_deg` in `[0, 180]` deg in the body `x-z` plane (`sideslip_deg = 0.0`), with spacecraft velocity unit vector `u_sc = (cos(theta), 0, sin(theta))` and incoming relative flow unit vector `u_flow = -u_sc` under `velocity_convention = "spacecraft_relative_to_atmosphere"` (`v_rel = v_eci - omega_earth x r_eci - u_wind`).
- **Atmosphere:** Caller-supplied local neutral species number densities (`m^-3`, any recognised species in `domain/species.py`), neutral temperature `temperature_k > 0` (`K`), and `relative_speed_m_s > 0` (`m/s`). To evaluate another epoch, altitude, or location, supply updated species densities and temperature directly from any external model (e.g. NRLMSIS, JB2008, TIE-GCM, or WAM-IPE) without installing Fortran packages here.
- **Surface model:** Diffuse Sentman re-emission (`surface_model = "sentman_diffuse"`) with caller-supplied `accommodation` in `[0, 1]` and `wall_temperature_k > 0` (`K`). Requests outside the implemented family (e.g. `array_width_m < bus_width_m`, mismatched `geometry.array_length_m != bus_length_m`, unknown/misspelled fields, non-zero sideslip, non-finite inputs, unknown species, or `"cll"`) are rejected explicitly with `status: "unsupported_input"` (CLI exit code `2`, Python `UnsupportedInputError`, HTTP `422`) rather than silently ignored.
- **Compatibility note on HTTP endpoints:** `POST /cavity-force` invokes the shared parallel-cavity solver; `POST /drag` is retained strictly for backward compatibility and computes only the legacy scalar species-weighted effective `C_D`.

### Runnable CLI Examples (Supplied Atmospheric States)

**1. Reproduce Paper III's reference case (`2022-02-04 14:00 UTC`, 210 km, broadside `90°`, `D = 0.26300184 N`):**
```bash
python -m thermosphere_consequence.cli.main cavity-force \
  --config examples/reference_starlink_proxy.json --format json
```
Compare methods explicitly on the exact same input (`v3_pair_kinetic`, `v2_collimated_area`, or explicit legacy `v1_legacy_centroid`):
```bash
python -m thermosphere_consequence.cli.main cavity-force \
  --config examples/reference_starlink_proxy.json --method v2_collimated_area --format text
python -m thermosphere_consequence.cli.main cavity-force \
  --config examples/reference_starlink_proxy.json --method v1_legacy_centroid --format text
```

**2. Run a second supported compact deep-cavity geometry (`1.2 x 1.0 x 0.2 m` bus, `2.0 m` array, `0.6 m` gap, `45°` pitch, supplied 350 km state):**
```bash
python -m thermosphere_consequence.cli.main cavity-force \
  --config examples/compact_deep_cavity.json --format json
```

### Runnable Python Callable Example
```python
from thermosphere_consequence import (
    CavityAtmosphereState,
    ParallelCavityGeometry,
    compute_parallel_cavity_forces,
    starlink_like_cavity,
    starlink_reference_atmosphere,
)

# 1. Paper III reference case
ref = compute_parallel_cavity_forces(
    geometry=starlink_like_cavity(),
    atmosphere=starlink_reference_atmosphere(),
    pitch_deg=90.0,
    method="v3_pair_kinetic",
)
print(ref.drag_n, ref.body_force_n, ref.inverse_ballistic_coefficient_m2_kg)

# 2. Custom supported geometry with supplied atmosphere
geom = ParallelCavityGeometry(
    bus_length_m=1.2, bus_width_m=1.0, bus_height_m=0.2,
    array_width_m=2.0, gap_m=0.6, mass_kg=120.0,
)
atm = CavityAtmosphereState(
    number_densities_m3={"O": 3.5e14, "N2": 4.0e13, "He": 1.5e13, "H": 2.0e11},
    temperature_k=1400.0,
    relative_speed_m_s=7350.0,
)
out = compute_parallel_cavity_forces(
    geometry=geom, atmosphere=atm, pitch_deg=45.0,
    method="v3_pair_kinetic", accommodation=0.90, wall_temperature_k=300.0,
)
print(out.to_json())
```

### Connecting to an Orbit Propagator
At each integrator evaluation `(r_eci, v_eci, t)`:
1. Compute co-rotating relative velocity `v_rel = v_eci - omega_earth x r_eci - u_wind` and speed `V = ||v_rel||`.
2. Obtain local species number densities `{n_j}` and neutral temperature `T_inf` at `(r_eci, t)` from your atmospheric model, and resolve the spacecraft attitude pitch angle `theta` between the body `+x` axis and `v_rel` in the body `x-z` plane.
3. Call `compute_parallel_cavity_forces(...)` to obtain `F_body` (`force.body_frame_N`, in N) or `(drag_N, lift_z_ram_N)`.
4. Transform into inertial acceleration:
   - General body-to-ECI rotation matrix `R_body_to_eci`: `a_aero_eci = (1 / mass_kg) * (R_body_to_eci @ F_body)`.
   - Ram-vertical pitch plane basis (`x_ram = v_rel / V`, `z_ram = unit(r_hat - (r_hat . x_ram) * x_ram)`): `a_aero_eci = (1 / mass_kg) * (-drag_N * x_ram + lift_z_ram_N * z_ram)`.

## External Data & Licensed Models (Not Redistributed)
- **GFZ Potsdam Kp/ap (CC BY 4.0) & CelesTrak F10.7:** retrieved via `python scripts/fetch_drivers.py` and pinned in `evidence/DATA_MANIFEST_PAPER3.json`.
- **Official NRLMSIS 2.0 & 2.1 Fortran packages:** governed by U.S. Naval Research Laboratory academic/non-commercial research licences (US Patent 10,641,925) and NOT redistributed here. Obtain directly from `https://map.nrl.navy.mil/map/pub/nrl/NRLMSIS/`, verify digests against `third_party/nrlmsis_asset_manifest.yaml`, and build local drivers via `bash scripts/build_nrlmsis2_driver.sh 2.1`.

## Scientific Limitations
- Free-molecular single-impact regime (`Kn >> 1`) on idealised centred parallel-rectangle geometries at prescribed attitudes; secondary inter-panel reflections (DSMC trapping) and coupled rotational dynamics are not modelled.
- Parallel-pair kinetic quadrature (`V3-pair`) and continuous collimated area (`V2`) share unoccluded exterior Sentman terms and omit exterior 3D bus-sidewall overhang occlusion (`V3-full` is evaluated only on the wide-overhang proxy, at most `-0.144%`). Close `V2`-versus-`V3-pair` agreement therefore does not establish a full-geometry compact-spacecraft accuracy bound; whether `V2` suffices depends on the required force tolerance and exterior-occlusion scope.
- Nominal accommodation (`0.998`), CLL constants, and Capella scalar reference (`0.085 m^2/kg`) are literature-adopted/external inputs, not fitted to the February 2022 event; Walker–Mehta–Koller CLL (`-36.1%` to `+6.8%`) is a deterministic sensitivity sweep, not a flight-calibrated uncertainty distribution.
- Agreement among numerical implementations (`V2`, `V3-pair`, `V3-full`, independent 5D particle MC) establishes mathematical consistency under shared assumptions, not empirical flight-data accuracy margins.

## Acknowledgements & Licence
- Original code and documentation: Apache License 2.0 (`LICENSE`, `NOTICE`).
- The author thanks the U.S. Naval Research Laboratory Technology Transfer and Patent Offices for written confirmation permitting open, non-commercial scientific research use of NRLMSIS 2.0 and 2.1 under their academic research licences; MSIS® is a registered trademark of the U.S. Government.
