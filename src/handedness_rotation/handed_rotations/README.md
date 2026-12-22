# handed_rotations

## Overview

Concrete `HandedRotation` classes: one rotation, or N rotations sharing one handedness. Each wraps a representation of the `rotation` package and keeps it through every operation.

## Components

| Component | Description |
| --------- | ----------- |
| [single.py](./single.py) | `SingleHandedRotation`: factories, representation conversion, composition, Euler angles, and handedness conversion |
| [batch.py](./batch.py) | `BatchHandedRotation`: the same operations vectorized, plus gathering, indexing, iteration, and the mean |

## Examples

```python
import numpy as np
from rotation import RotationMatrices

from handedness_rotation import Axis, BatchHandedRotation, CoordinateHandedness

rotations = BatchHandedRotation.random(
    RotationMatrices, 4, np.random.default_rng(0), CoordinateHandedness.RIGHT
)
x_axes = rotations.extract_axis_rotation(Axis.X)  # shape (4, 3)
mean = rotations.mean()  # SingleHandedRotation
```
