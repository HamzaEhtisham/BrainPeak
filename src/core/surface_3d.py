"""Deterministic CPU surface meshing for binary medical-image masks.

Input arrays use (z, y, x) order and coordinates are emitted as centered
physical (x, y, z) millimeters. No visualization or imaging dependency beyond
NumPy and SciPy is required.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

DETAIL_MAX_DIM = {"low": 48, "medium": 72, "high": 96}
MAX_EXPOSED_QUADS = 600_000
SMOOTHING_ITERATIONS = 5


class SurfaceMeshError(ValueError):
    """Raised when an input mask cannot safely be meshed."""


@dataclass(slots=True)
class _Mesh:
    vertices: np.ndarray
    faces: np.ndarray


def _max_preserving_downsample(mask: np.ndarray, max_dim: int) -> tuple[np.ndarray, np.ndarray]:
    factors = np.maximum(1, np.ceil(np.asarray(mask.shape, dtype=np.float64) / max_dim)).astype(np.int64)
    if np.all(factors == 1):
        return mask.copy(), factors
    # A local maximum before decimation ensures small positive components are not
    # erased as they would be by ordinary nearest-neighbor sampling.
    filtered = maximum_filter(mask, size=tuple(int(value) for value in factors), mode="constant", cval=0)
    reduced = filtered[:: int(factors[0]), :: int(factors[1]), :: int(factors[2])]
    return np.asarray(reduced, dtype=bool), factors


def _exposed_faces(mask: np.ndarray) -> tuple[list[tuple[int, int, np.ndarray]], int]:
    faces: list[tuple[int, int, np.ndarray]] = []
    total = 0
    for axis in range(3):
        for side in (-1, 1):
            neighbor = np.zeros_like(mask)
            destination = [slice(None)] * 3
            source = [slice(None)] * 3
            if side < 0:
                destination[axis] = slice(1, None)
                source[axis] = slice(None, -1)
            else:
                destination[axis] = slice(None, -1)
                source[axis] = slice(1, None)
            neighbor[tuple(destination)] = mask[tuple(source)]
            exposed = mask & ~neighbor
            count = int(np.count_nonzero(exposed))
            total += count
            if count:
                faces.append((axis, side, np.argwhere(exposed)))
    return faces, total


def _face_vertices(
    exposed_faces: list[tuple[int, int, np.ndarray]],
    effective_spacing_zyx: np.ndarray,
    direction: np.ndarray,
) -> np.ndarray:
    offsets = np.asarray(
        [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)],
        dtype=np.float64,
    )
    all_corners: list[np.ndarray] = []
    for axis, side, voxel_centers in exposed_faces:
        remaining = [item for item in range(3) if item != axis]
        first_axis, second_axis = remaining
        winding_normal = np.cross(
            direction[:, first_axis] * effective_spacing_zyx[first_axis],
            direction[:, second_axis] * effective_spacing_zyx[second_axis],
        )
        outward_normal = direction[:, axis] * side
        face_offsets = offsets if float(np.dot(winding_normal, outward_normal)) > 0.0 else offsets[[0, 3, 2, 1]]
        centers = voxel_centers.astype(np.float64)
        centers[:, axis] += side * 0.5
        corners = np.repeat(centers[:, None, :], 4, axis=1)
        corners[:, :, first_axis] += face_offsets[None, :, 0]
        corners[:, :, second_axis] += face_offsets[None, :, 1]
        all_corners.append(corners.reshape(-1, 3))
    return np.concatenate(all_corners, axis=0)


def _taubin_smooth(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, Any]:
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]), axis=0)
    edges.sort(axis=1)
    edges = np.unique(edges, axis=0)
    rows = np.concatenate((edges[:, 0], edges[:, 1]))
    columns = np.concatenate((edges[:, 1], edges[:, 0]))
    adjacency = coo_matrix(
        (np.ones(rows.size, dtype=np.float32), (rows, columns)),
        shape=(vertices.shape[0], vertices.shape[0]),
    ).tocsr()
    adjacency.data.fill(1.0)
    degree = np.asarray(adjacency.sum(axis=1), dtype=np.float32).reshape(-1, 1)
    component_count, component_ids = connected_components(adjacency, directed=False, return_labels=True)

    smoothed = vertices.astype(np.float32, copy=True)
    for _ in range(SMOOTHING_ITERATIONS):
        averages = adjacency.dot(smoothed) / np.maximum(degree, 1.0)
        smoothed += np.float32(0.42) * (averages - smoothed)
        averages = adjacency.dot(smoothed) / np.maximum(degree, 1.0)
        smoothed += np.float32(-0.44) * (averages - smoothed)

    triangle_vertices = smoothed[faces]
    signed_six_volume = np.einsum(
        "ij,ij->i",
        triangle_vertices[:, 0],
        np.cross(triangle_vertices[:, 1], triangle_vertices[:, 2]),
    )
    face_components = component_ids[faces[:, 0]]
    component_volumes = np.bincount(
        face_components,
        weights=signed_six_volume,
        minlength=component_count,
    )
    inverted = component_volumes[face_components] < 0.0
    if np.any(inverted):
        faces[inverted] = faces[inverted][:, [0, 2, 1]]
    return smoothed, adjacency


def _area_weighted_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    triangles = vertices[faces]
    area_vectors = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals = np.zeros_like(vertices, dtype=np.float32)
    for corner in range(3):
        np.add.at(normals, faces[:, corner], area_vectors)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    degenerate = lengths[:, 0] <= np.finfo(np.float32).eps
    if np.any(degenerate):
        radial = vertices[degenerate] - np.mean(vertices, axis=0, keepdims=True)
        radial_lengths = np.linalg.norm(radial, axis=1, keepdims=True)
        radial[radial_lengths[:, 0] <= np.finfo(np.float32).eps] = (0.0, 0.0, 1.0)
        normals[degenerate] = radial
        lengths[degenerate] = np.linalg.norm(radial, axis=1, keepdims=True)
    normals /= np.maximum(lengths, np.finfo(np.float32).eps)
    return normals.astype(np.float32, copy=False)


def _b64(array: np.ndarray, dtype: str) -> str:
    little_endian = np.asarray(array, dtype=np.dtype(dtype), order="C")
    return base64.b64encode(little_endian.tobytes(order="C")).decode("ascii")


def mesh_binary_mask(
    mask: np.ndarray,
    *,
    spacing_mm_zyx: tuple[float, float, float] | list[float],
    origin_mm: tuple[float, float, float] | list[float],
    direction: tuple[float, ...] | list[float],
    center_zyx: tuple[float, float, float] | list[float] | None = None,
    detail: str = "medium",
) -> dict[str, Any]:
    """Create a smoothed indexed triangle mesh from a 3-D mask.

    ``center_zyx`` is the shared voxel-space center used for brain, prediction,
    and ground-truth meshes. Pass the brain-mask center to keep all meshes in
    exactly the same physical frame.
    """

    if detail not in DETAIL_MAX_DIM:
        raise SurfaceMeshError("detail must be one of: low, medium, high")
    source = np.asarray(mask)
    if source.ndim != 3:
        raise SurfaceMeshError(f"surface mask must be 3-D; received shape {source.shape}")
    if not np.isin(source, (0, 1, False, True)).all():
        raise SurfaceMeshError("surface mask must contain only binary 0/1 values")
    binary = source.astype(bool, copy=False)
    spacing = np.asarray(spacing_mm_zyx, dtype=np.float64)
    origin = np.asarray(origin_mm, dtype=np.float64)
    direction_matrix = np.asarray(direction, dtype=np.float64).reshape(3, 3)
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0.0):
        raise SurfaceMeshError("spacing_mm_zyx must contain three finite positive values")
    if origin.shape != (3,) or not np.isfinite(origin).all() or not np.isfinite(direction_matrix).all():
        raise SurfaceMeshError("origin and direction metadata must be finite")

    original_shape = np.asarray(binary.shape, dtype=np.int64)
    reduced, _ = _max_preserving_downsample(binary, DETAIL_MAX_DIM[detail])
    meshed_shape = np.asarray(reduced.shape, dtype=np.int64)
    scale = original_shape.astype(np.float64) / meshed_shape.astype(np.float64)
    effective_spacing = spacing * scale
    common_center = np.asarray(center_zyx if center_zyx is not None else (original_shape - 1) / 2.0, dtype=np.float64)
    if common_center.shape != (3,) or not np.isfinite(common_center).all():
        raise SurfaceMeshError("center_zyx must contain three finite coordinates")
    center_world_mm = origin + direction_matrix @ (common_center * spacing)

    base_result: dict[str, Any] = {
        "detail": detail,
        "meshing_method": "numpy_exposed_faces_smoothed",
        "original_shape": [int(value) for value in original_shape],
        "meshed_shape": [int(value) for value in meshed_shape],
        "spacing_mm": [float(value) for value in spacing],
        "effective_spacing_mm": [float(value) for value in effective_spacing],
        "spacing_order": "zyx",
        "center_mm": [float(value) for value in center_world_mm],
        "bounds_mm": None,
        "vertex_count": 0,
        "triangle_count": 0,
        "positions_b64": "",
        "normals_b64": "",
        "indices_b64": "",
        "dtype_positions": "float32",
        "dtype_indices": "uint32",
    }
    if not np.any(reduced):
        base_result["message"] = "No surface voxels detected"
        return base_result

    exposed_faces, face_count = _exposed_faces(reduced)
    if face_count > MAX_EXPOSED_QUADS:
        raise SurfaceMeshError(
            f"mask surface is too fragmented for safe meshing ({face_count} exposed faces; limit {MAX_EXPOSED_QUADS})"
        )
    corner_coordinates = _face_vertices(exposed_faces, effective_spacing, direction_matrix)
    half_grid = np.rint(corner_coordinates * 2.0).astype(np.int32)
    unique_half_grid, inverse = np.unique(half_grid, axis=0, return_inverse=True)
    quads = inverse.reshape(-1, 4).astype(np.uint32, copy=False)
    faces = np.stack(
        (
            quads[:, [0, 1, 2]],
            quads[:, [0, 2, 3]],
        ),
        axis=1,
    ).reshape(-1, 3).astype(np.uint32, copy=False)

    reduced_indices = unique_half_grid.astype(np.float64) / 2.0
    source_indices = (reduced_indices + 0.5) * scale - 0.5
    local_zyx_mm = (source_indices - common_center) * spacing
    vertices = (local_zyx_mm @ direction_matrix.T).astype(np.float32)
    vertices, _ = _taubin_smooth(vertices, faces)
    normals = _area_weighted_normals(vertices, faces)
    if not np.isfinite(vertices).all() or not np.isfinite(normals).all():
        raise SurfaceMeshError("surface mesh produced non-finite coordinates or normals")

    minimum = np.min(vertices, axis=0)
    maximum = np.max(vertices, axis=0)
    base_result.update(
        {
            "bounds_mm": {
                "min_xyz": [float(value) for value in minimum],
                "max_xyz": [float(value) for value in maximum],
                "size_xyz": [float(value) for value in maximum - minimum],
            },
            "vertex_count": int(vertices.shape[0]),
            "triangle_count": int(faces.shape[0]),
            "positions_b64": _b64(vertices, "<f4"),
            "normals_b64": _b64(normals, "<f4"),
            "indices_b64": _b64(faces, "<u4"),
        }
    )
    return base_result
