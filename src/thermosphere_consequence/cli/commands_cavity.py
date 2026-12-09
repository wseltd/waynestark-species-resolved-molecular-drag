"""Thin CLI adapter for the shared parallel-rectangle cavity force solver (`cavity-force`)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from ..aerodynamics.parallel_cavity import (
    SUPPORTED_METHODS,
    evaluate_parallel_cavity_request,
)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--config",
        type=Path,
        help="path to a JSON request file specifying geometry, supplied atmosphere, attitude, and surface parameters",
    )
    src.add_argument(
        "--preset",
        choices=("starlink-reference",),
        help="use Paper III's archived 2022-02-04 14:00 UTC 210 km reference state and Starlink-like proxy geometry",
    )
    parser.add_argument(
        "--method",
        choices=SUPPORTED_METHODS,
        default=None,
        help="override calculation method (default: config value or v3_pair_kinetic)",
    )
    parser.add_argument(
        "--pitch-deg",
        type=float,
        default=None,
        help="override pitch angle in degrees [0, 180] in the body x-z plane",
    )
    parser.add_argument(
        "--accommodation",
        type=float,
        default=None,
        help="override Sentman energy accommodation coefficient alpha in [0, 1]",
    )
    parser.add_argument(
        "--format",
        choices=("json", "text"),
        default="json",
        help="output format (default: json)",
    )


def _format_text(result: dict[str, Any]) -> str:
    if result.get("status") != "ok":
        return f"UNSUPPORTED INPUT ({result.get('field') or 'request'}): {result.get('reason')}"
    f = result["force"]
    g = result["geometry"]
    c = result["coordinate_frame_and_velocity_convention"]
    lines = [
        f"Method:         {result['selected_method']} (legacy={result['legacy_reproduction_mode']})",
        f"Geometry:       {g['name']} (L_x={g['bus_length_m']} m, W_b={g['bus_width_m']} m, "
        f"H_b={g['bus_height_m']} m, W_a={g['array_width_m']} m, gap={g['gap_m']} m)",
        f"Attitude:       pitch={c['pitch_deg']} deg, sideslip={c['sideslip_deg']} deg ({c['frame']})",
        f"Force (body):   [{f['body_frame_N'][0]:.8e}, {f['body_frame_N'][1]:.8e}, {f['body_frame_N'][2]:.8e}] N",
        f"Drag / Lift:    D={f['drag_N']:.8e} N | L_z_ram={f['lift_z_ram_N']:.8e} N",
        f"C_D / C_D*A:    C_D={f['drag_coefficient_C_D']:.6f} (A_ref={f['reference_area_m2']:.4f} m^2) | "
        f"C_D*A={f['drag_area_m2']:.6f} m^2",
    ]
    if f.get("inverse_ballistic_coefficient_m2_kg") is not None:
        lines.append(
            f"C_D*A/m:        {f['inverse_ballistic_coefficient_m2_kg']:.6f} m^2/kg (mass={g['mass_kg']} kg)"
        )
    return "\n".join(lines)


def run(args: argparse.Namespace) -> int:
    if args.config is not None:
        request: dict[str, Any] = json.loads(args.config.read_text(encoding="utf-8"))
    else:
        request = {"preset": args.preset}
    if args.method is not None:
        request["method"] = args.method
    if args.pitch_deg is not None:
        request["pitch_deg"] = args.pitch_deg
    if args.accommodation is not None:
        request["accommodation"] = args.accommodation

    result = evaluate_parallel_cavity_request(request)
    if args.format == "json":
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        print(_format_text(result))
    return 0 if result.get("status") == "ok" else 2
