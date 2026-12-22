# HandednessRotation

## Overview

`handedness_rotation` tags the 3D rotations of [rotation](https://github.com/ry-yoshida-dev/Rotation) with the `CoordinateHandedness` of [cartesian-axis-3d](https://github.com/ry-yoshida-dev/CartesianAxis3D). Any representation of `rotation` can be wrapped, single or batched. Composition and comparison require matching tags. `to_opposite_handedness` converts a rotation between conventions by reflecting one axis.

| Class | Wraps |
| --- | --- |
| `SingleHandedRotation` | One `rotation.SingleRotation`: `RotationMatrix`, `Quaternion`, or `RotationVector` |
| `BatchHandedRotation` | One `rotation.BatchRotation`: `RotationMatrices`, `Quaternions`, or `RotationVectors` |

## Installation

```bash
pip install .
```

## Usage

```python
import numpy as np
from rotation import Quaternion, RotationMatrices

from handedness_rotation import (
    Axis,
    BatchHandedRotation,
    CoordinateHandedness,
    SingleHandedRotation,
)

right = CoordinateHandedness.RIGHT
yaw = SingleHandedRotation.from_axis_angle(Quaternion, Axis.Z, np.pi / 6, right)
poses = BatchHandedRotation.random(
    RotationMatrices, 100, np.random.default_rng(0), right
)

# BatchHandedRotation; mixing handedness raises HandednessMismatchError
turned = yaw @ poses
left_handed = turned.to_opposite_handedness(flip_axis=Axis.Z)
```
