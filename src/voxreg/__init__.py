"""Physical-space image registration using xarray-based VoxelData."""

from voxreg.geometry import position_to_world
from voxreg.registration import register
from voxreg.resampling import resample, sample_displacement
from voxreg.results import RegistrationUpdate
from voxreg.stages import Stage
from voxreg.storage import bounded_threads
from voxreg.transforms import (
    Affine,
    BSpline,
    Composite,
    DisplacementField,
    Transform,
)

__all__ = [
    "Affine",
    "BSpline",
    "Composite",
    "DisplacementField",
    "RegistrationUpdate",
    "Stage",
    "Transform",
    "bounded_threads",
    "position_to_world",
    "register",
    "resample",
    "sample_displacement",
]
