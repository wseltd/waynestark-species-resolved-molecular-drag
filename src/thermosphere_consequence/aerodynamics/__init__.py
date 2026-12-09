"""Pure drag kernels and the shared parallel-rectangle cavity solver. No I/O, no HTTP, no external models."""
from .parallel_cavity import (
    CavityAtmosphereState,
    CavityMethod,
    ExactParallelCavityQuadrature,
    ParallelCavityForceResult,
    ParallelCavityGeometry,
    SUPPORTED_METHODS,
    SUPPORTED_SURFACE_MODELS,
    SUPPORTED_VELOCITY_CONVENTIONS,
    UnsupportedInputError,
    compute_parallel_cavity_forces,
    evaluate_parallel_cavity_request,
    starlink_like_cavity,
    starlink_reference_atmosphere,
)

__all__ = [
    "CavityAtmosphereState",
    "CavityMethod",
    "ExactParallelCavityQuadrature",
    "ParallelCavityForceResult",
    "ParallelCavityGeometry",
    "SUPPORTED_METHODS",
    "SUPPORTED_SURFACE_MODELS",
    "SUPPORTED_VELOCITY_CONVENTIONS",
    "UnsupportedInputError",
    "compute_parallel_cavity_forces",
    "evaluate_parallel_cavity_request",
    "starlink_like_cavity",
    "starlink_reference_atmosphere",
]
