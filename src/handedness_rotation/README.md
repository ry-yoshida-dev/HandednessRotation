# handedness_rotation

## Overview

Rotations of the `rotation` package tagged with `CoordinateHandedness`, and the axis and order types used by Euler angles. Public names are re-exported from [`__init__.py`](./__init__.py).

## Components

| Component | Description |
| --------- | ----------- |
| [handed_rotation.py](./handed_rotation.py) | `HandedRotation`: operations shared by single and batch rotations with a handedness tag |
| [handed_rotations/](./handed_rotations/README.md) | `SingleHandedRotation` and `BatchHandedRotation` |
| [handedness_mismatch_error.py](./handedness_mismatch_error.py) | `HandednessMismatchError` raised when operands differ in handedness |
| [axis/](./axis/README.md) | Single rotation axes: intrinsic, extrinsic, and roll / pitch / yaw |
| [order/](./order/README.md) | Euler rotation orders |
| [euler/](./euler/README.md) | `EulerAngles` and `EulerIndexMapper` |
| [py.typed](./py.typed) | Marker declaring the package as typed for static analysers |
