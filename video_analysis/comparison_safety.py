"""Pair validation and collision-safe result folders for cross-camera work."""

from datetime import datetime
from pathlib import Path
import uuid


_ALLOWED_PAIRS = {
    frozenset(("ABC_1", "ABC_2")): "ABC_1_vs_ABC_2",
    frozenset(("XYZ_1", "XYZ_2")): "XYZ_1_vs_XYZ_2",
}


def _camera_id(value):
    name = Path(str(value)).stem.upper()
    if name in {"ABC_1", "ABC_2", "XYZ_1", "XYZ_2"}:
        return name
    raise ValueError("Camera input must identify one of ABC_1, ABC_2, XYZ_1, or XYZ_2: {}".format(value))


def validate_camera_pair(camera_a, camera_b):
    """Return the canonical pair folder name or reject unapproved pairing."""
    first, second = _camera_id(camera_a), _camera_id(camera_b)
    key = frozenset((first, second))
    pair_name = _ALLOWED_PAIRS.get(key)
    if pair_name is None:
        raise ValueError("Only ABC_1↔ABC_2 and XYZ_1↔XYZ_2 comparisons are permitted.")
    return pair_name


def create_pair_run_dir(base_dir, camera_a, camera_b, *, now=None):
    """Create a unique per-pair output folder. Existing runs are never reused."""
    pair_name = validate_camera_pair(camera_a, camera_b)
    stamp = (now or datetime.now()).strftime("%Y%m%d_%H%M%S_%f")
    parent = Path(base_dir) / pair_name
    parent.mkdir(parents=True, exist_ok=True)
    for _ in range(10):
        output = parent / "run_{}_{}".format(stamp, uuid.uuid4().hex[:8])
        try:
            output.mkdir()
            return output
        except FileExistsError:
            continue
    raise FileExistsError("Could not allocate a unique result directory under {}".format(parent))
