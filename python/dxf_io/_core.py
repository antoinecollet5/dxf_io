"""Python layer on top of the Rust DXF parser/writer.

Wraps the compiled extension (:mod:`dxf_io._dxf_io`) with numpy-friendly helpers,
connected-component extraction, and optional PyVista / manifold3d conversion.
"""

from __future__ import annotations

import os
import warnings
from typing import TYPE_CHECKING, Any, overload

import numpy as np

try:
    from . import _dxf_io as _rs
except ImportError as exc:  # pragma: no cover - depends on the installation
    import sys

    raise ImportError(
        "The compiled extension of dxf_io (dxf_io._dxf_io) is missing or was built for "
        f"another Python version (this is Python {sys.version_info.major}."
        f"{sys.version_info.minor}). In a development checkout, rebuild it with "
        "`uv sync --reinstall-package dxf_io` (or `maturin develop --release`); "
        "otherwise reinstall dxf_io with pip."
    ) from exc

if TYPE_CHECKING:
    import logging

    import pyvista as pv

try:  # PyVista is optional.
    import pyvista as _pv

    HAS_PYVISTA = True
except ImportError:  # pragma: no cover - depends on the environment
    _pv = None
    HAS_PYVISTA = False


def parse_dxf_fast(dxf_file: str | os.PathLike[str], decimals: int = 6) -> dict[str, np.ndarray]:
    """Parse the SOLID and 3DFACE entities of an ASCII DXF file.

    Quads are split into two triangles, and vertices that are equal once rounded to
    ``decimals`` places are merged. An entity whose 4th corner is missing, or equal to
    its 3rd corner (DXF convention) or to its 1st one (common exporter shortcut) once
    rounded, is a triangle. SOLID corners are in the DXF "zig-zag" order.

    Files are read and parsed in Rust, using all the available cores, without holding
    the GIL.

    Parameters
    ----------
    dxf_file : str or path-like
        Path to a DXF file, or the DXF content itself (any string containing a newline).
    decimals : int, optional
        Number of decimal places used to decide that two vertices are identical.

    Returns
    -------
    dict
        ``"points"`` (N, 3) float64, ``"faces"`` (M, 3) intp and ``"labels"`` (N,) intp,
        the connected-component id of each point.
    """
    if isinstance(dxf_file, str) and "\n" in dxf_file:
        points, faces, labels = _rs.parse_dxf_bytes(dxf_file.encode("utf-8"), decimals)
    else:
        points, faces, labels = _rs.parse_dxf_file(dxf_file, decimals)
    return {
        "points": points,
        "faces": faces.astype(np.intp, copy=False),
        "labels": labels.astype(np.intp, copy=False),
    }


@overload
def write_dxf_fast(points: np.ndarray, faces: np.ndarray, output_file: None = None) -> str: ...
@overload
def write_dxf_fast(
    points: np.ndarray, faces: np.ndarray, output_file: str | os.PathLike[str]
) -> None: ...
def write_dxf_fast(
    points: np.ndarray,
    faces: np.ndarray,
    output_file: str | os.PathLike[str] | None = None,
) -> str | None:
    """Write a triangle mesh as 3DFACE entities.

    Parameters
    ----------
    points : numpy.ndarray
        (N, 3) vertex coordinates.
    faces : numpy.ndarray
        (M, 3) vertex indices.
    output_file : str or path-like, optional
        If given, the DXF is streamed to this file and nothing is returned. This avoids
        building the whole document in memory.

    Returns
    -------
    str or None
        The DXF content if ``output_file`` is None, otherwise None.

    Raises
    ------
    ValueError
        If the arrays do not have shape (N, 3) or a face index is out of range.
    """
    pts = np.ascontiguousarray(points, dtype=np.float64)
    fcs = np.ascontiguousarray(faces, dtype=np.int64)
    if pts.ndim != 2 or fcs.ndim != 2:
        raise ValueError("points and faces must be 2D arrays of shape (N, 3)")
    if output_file is None:
        return _rs.write_dxf_string(pts, fcs)
    _rs.write_dxf_file(output_file, pts, fcs)
    return None


class MeshWithAttributes:
    """Triangle mesh with optional point and cell data.

    Parameters
    ----------
    points : numpy.ndarray
        (N, 3) vertex coordinates (converted to float64).
    faces : numpy.ndarray
        (M, 3) vertex indices of the triangles (converted to intp).
    labels : numpy.ndarray, optional
        (N,) connected-component id of each vertex. All zeros by default.
    point_data : dict of str to numpy.ndarray, optional
        Arrays of length N, attached to the vertices.
    cell_data : dict of str to numpy.ndarray, optional
        Arrays of length M, attached to the triangles.

    Examples
    --------
    >>> import numpy as np
    >>> mesh = MeshWithAttributes(
    ...     np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
    ...     np.array([[0, 1, 2]]),
    ...     cell_data={"area": np.array([0.5])},
    ... )
    >>> mesh.n_points, mesh.n_faces, mesh.n_components
    (3, 1, 1)
    """

    def __init__(
        self,
        points: np.ndarray,
        faces: np.ndarray,
        labels: np.ndarray | None = None,
        point_data: dict[str, np.ndarray] | None = None,
        cell_data: dict[str, np.ndarray] | None = None,
    ) -> None:
        self.points = np.asarray(points, dtype=np.float64)
        self.faces = np.asarray(faces, dtype=np.intp)
        self.labels = (
            np.zeros(len(self.points), dtype=np.intp)
            if labels is None
            else np.asarray(labels, dtype=np.intp)
        )
        self.point_data: dict[str, np.ndarray] = point_data or {}
        self.cell_data: dict[str, np.ndarray] = cell_data or {}

    @property
    def n_points(self) -> int:
        """Number of vertices."""
        return len(self.points)

    @property
    def n_faces(self) -> int:
        """Number of triangles."""
        return len(self.faces)

    @property
    def n_components(self) -> int:
        """Number of connected components."""
        return int(np.max(self.labels)) + 1 if len(self.labels) else 0

    @overload
    def to_dxf(self, output_file: None = None) -> str: ...
    @overload
    def to_dxf(self, output_file: str | os.PathLike[str]) -> None: ...
    def to_dxf(self, output_file: str | os.PathLike[str] | None = None) -> str | None:
        """Export to DXF (3DFACE entities). See :func:`write_dxf_fast`."""
        return write_dxf_fast(self.points, self.faces, output_file)

    def to_pyvista(self) -> pv.PolyData:
        """Convert to a :class:`pyvista.PolyData` (requires PyVista)."""
        if _pv is None:
            raise ImportError("PyVista is required: pip install dxf_io[visualization]")
        cells = np.hstack((np.full((len(self.faces), 1), 3, dtype=np.intp), self.faces))
        poly = _pv.PolyData(self.points, cells.ravel())
        for name, data in self.point_data.items():
            poly.point_data[name] = data
        for name, data in self.cell_data.items():
            poly.cell_data[name] = data
        return poly


def _split_components(
    points: np.ndarray, faces: np.ndarray, labels: np.ndarray
) -> list[MeshWithAttributes]:
    """Split a mesh into its connected components, renumbering vertices from zero.

    Runs in O(N) whatever the number of components: points and faces are grouped by
    component with one stable (radix) sort each, and every component is a slice.
    Vertices and faces keep their original relative order inside each component.
    """
    n_comp = int(labels.max()) + 1 if len(labels) else 0
    point_order = np.argsort(labels, kind="stable")
    point_counts = np.bincount(labels, minlength=n_comp)
    point_starts = np.concatenate(([0], np.cumsum(point_counts)))
    # Index of every point inside its own component.
    local = np.empty(len(labels), dtype=np.intp)
    local[point_order] = np.arange(len(labels)) - np.repeat(point_starts[:-1], point_counts)
    # All three vertices of a face share one component, so the first one is enough.
    face_labels = labels[faces[:, 0]]
    face_order = np.argsort(face_labels, kind="stable")
    face_starts = np.concatenate(([0], np.cumsum(np.bincount(face_labels, minlength=n_comp))))
    sorted_points = points[point_order]
    sorted_faces = local[faces[face_order]]
    return [
        MeshWithAttributes(
            sorted_points[point_starts[c] : point_starts[c + 1]],
            sorted_faces[face_starts[c] : face_starts[c + 1]],
            np.zeros(int(point_counts[c]), dtype=np.intp),
        )
        for c in range(n_comp)
    ]


def _edge_statistics(
    faces: np.ndarray,
    n_points: int,
    face_labels: np.ndarray | None = None,
    n_labels: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Count the boundary and non-manifold edges of a triangle mesh, per label.

    A *boundary* edge belongs to a single triangle (a hole), a *non-manifold* edge to
    three triangles or more. ``face_labels`` assigns every triangle to a group (for
    instance its connected component) and the counts are returned for each group, from
    one pass over the whole mesh.

    Returns
    -------
    tuple of numpy.ndarray
        ``(n_boundary_edges, n_non_manifold_edges)``, two arrays of length ``n_labels``.
    """
    n_faces = len(faces)
    if n_faces == 0:
        return np.zeros(n_labels, dtype=np.intp), np.zeros(n_labels, dtype=np.intp)
    if face_labels is None:
        face_labels = np.zeros(n_faces, dtype=np.intp)
    tri = np.asarray(faces, dtype=np.int64)
    edges = np.concatenate((tri[:, (0, 1)], tri[:, (1, 2)], tri[:, (2, 0)]))
    edges.sort(axis=1)
    keys = edges[:, 0] * n_points + edges[:, 1]
    _, first, counts = np.unique(keys, return_index=True, return_counts=True)
    owner = face_labels[first % n_faces]  # edges are stacked in three blocks of n_faces
    boundary = np.bincount(owner[counts == 1], minlength=n_labels)
    non_manifold = np.bincount(owner[counts > 2], minlength=n_labels)
    return boundary, non_manifold


def diagnose_mesh(mesh: MeshWithAttributes | pv.PolyData) -> dict[str, Any]:
    """Return counts, bounds and the manifold status of a triangle mesh.

    Parameters
    ----------
    mesh : MeshWithAttributes or pyvista.PolyData
        The mesh to inspect. A PyVista mesh with non-triangular cells is triangulated
        first.

    Returns
    -------
    dict
        ``n_points``, ``n_faces``, ``bounds`` (``x``, ``y``, ``z`` min/max, NaN for a
        mesh without points), ``n_boundary_edges`` (edges used by a single triangle,
        i.e. holes), ``n_non_manifold_edges`` (edges used by three triangles or more),
        ``is_watertight`` (no boundary edge) and ``is_manifold`` (neither boundary nor
        non-manifold edge, which is what PyVista's ``is_manifold`` checks).
    """
    if isinstance(mesh, MeshWithAttributes):
        points, faces, n_faces = mesh.points, mesh.faces, mesh.n_faces
    else:
        n_faces = int(mesh.n_cells)
        tri = mesh if mesh.is_all_triangles else mesh.triangulate()
        points = np.asarray(tri.points)
        faces = np.asarray(tri.faces).reshape(-1, 4)[:, 1:4]
    if len(points):
        lo, hi = points.min(axis=0), points.max(axis=0)
        bounds = {axis: (float(lo[i]), float(hi[i])) for i, axis in enumerate("xyz")}
    else:
        bounds = {axis: (float("nan"), float("nan")) for axis in "xyz"}
    boundary, non_manifold = _edge_statistics(faces, len(points))
    n_boundary, n_non_manifold = int(boundary[0]), int(non_manifold[0])
    return {
        "n_points": len(points),
        "n_faces": n_faces,
        "bounds": bounds,
        "n_boundary_edges": n_boundary,
        "n_non_manifold_edges": n_non_manifold,
        "is_watertight": n_boundary == 0,
        "is_manifold": n_boundary == 0 and n_non_manifold == 0,
    }


def to_manifold3d(mesh: MeshWithAttributes | pv.PolyData) -> Any:
    """Convert a mesh to a :class:`manifold3d.Manifold` (requires manifold3d).

    manifold3d stores single precision (float32) coordinates. Translate meshes with
    very large coordinates (UTM, for instance) near the origin first.
    """
    try:
        import manifold3d
    except ImportError as e:
        raise ImportError("manifold3d is required: pip install dxf_io[manifold]") from e

    if isinstance(mesh, MeshWithAttributes):
        points, faces = mesh.points, mesh.faces
    else:
        tri = mesh if mesh.is_all_triangles else mesh.triangulate()
        points, faces = np.asarray(tri.points), np.asarray(tri.faces).reshape(-1, 4)[:, 1:4]
    return manifold3d.Manifold(
        manifold3d.Mesh(
            vert_properties=np.asarray(points, dtype=np.float32),
            tri_verts=np.asarray(faces, dtype=np.uint32),
        )
    )


def from_manifold3d(manifold: Any) -> MeshWithAttributes:
    """Convert a :class:`manifold3d.Manifold` back to a :class:`MeshWithAttributes`."""
    mesh = manifold.to_mesh()
    return MeshWithAttributes(mesh.vert_properties[:, :3], mesh.tri_verts)


def repair_mesh(mesh: MeshWithAttributes, min_face_count: int = 4) -> MeshWithAttributes:
    """Make a triangle mesh manifold: no boundary edge and no non-manifold edge.

    The repair runs in Rust and works in four steps:

    1. degenerate triangles (a repeated vertex) and duplicated triangles are removed;
    2. the triangles owning an edge shared by three triangles or more are removed;
    3. the connected pieces left with fewer than ``min_face_count`` triangles are removed;
    4. every hole is filled (small holes by ear clipping, large ones with a fan around the
       centroid of their outline), consistently with the orientation of the mesh.

    Geometry can therefore be dropped: use ``min_face_count=1`` to keep every piece.
    Point and cell data are not carried over, since vertices and triangles change. The
    result can still be non-manifold in rare cases, for instance when holes touch at a
    vertex in an intricate way: a :class:`UserWarning` then tells so. Check the result with
    :func:`diagnose_mesh`.

    Parameters
    ----------
    mesh : MeshWithAttributes
        The mesh to repair.
    min_face_count : int, optional
        Remove the connected pieces with fewer triangles than this. Default is 4.

    Returns
    -------
    MeshWithAttributes
        The repaired mesh, or ``mesh`` itself when it is already manifold.
    """
    if diagnose_mesh(mesh)["is_manifold"]:
        return mesh
    points, faces = _rs.repair_mesh(
        np.ascontiguousarray(mesh.points, dtype=np.float64),
        np.ascontiguousarray(mesh.faces, dtype=np.int64),
        max(int(min_face_count), 1),
    )
    repaired = MeshWithAttributes(points, faces)
    if not diagnose_mesh(repaired)["is_manifold"]:
        warnings.warn("The mesh could not be made manifold.", UserWarning, stacklevel=2)
    return repaired


def dxf_to_manifold_meshes(
    dxf_file: str | os.PathLike[str],
    decimals: int = 6,
    repair: bool = True,
    min_face_count: int = 4,
    logger: logging.Logger | None = None,
    use_pyvista: bool = True,
) -> list[Any]:
    """Parse a DXF file and return one triangle mesh per closed envelope.

    The file is split into connected components. Components with fewer than
    ``min_face_count`` triangles are discarded, the others are checked, and the
    non-manifold ones are repaired when ``repair`` is true (see :func:`repair_mesh`).

    Parameters
    ----------
    dxf_file : str or path-like
        Path to a DXF file, or its content.
    decimals : int, optional
        Number of decimal places used to merge identical vertices. Default is 6.
    repair : bool, optional
        Repair the non-manifold components (default, see :func:`repair_mesh`). Use
        ``False`` to get the components exactly as they are in the file.
    min_face_count : int, optional
        Discard the components with fewer triangles than this threshold, which catches
        degenerate fragments. The default, 4, is the smallest closed envelope (a
        tetrahedron): use 1 to keep open surfaces made of a few triangles.
    logger : logging.Logger, optional
        Receives the progress and the outcome of the repairs.
    use_pyvista : bool, optional
        Return :class:`pyvista.PolyData` objects when PyVista is installed. Otherwise
        :class:`MeshWithAttributes` objects are returned.

    Returns
    -------
    list
        One mesh per component, sorted by decreasing number of triangles.

    Raises
    ------
    ValueError
        If no ``SOLID`` / ``3DFACE`` triangle is found.
    FileNotFoundError
        If ``dxf_file`` is a path that does not exist.
    """
    data = parse_dxf_fast(dxf_file, decimals)
    points, faces, labels = data["points"], data["faces"], data["labels"]
    if len(faces) == 0:
        raise ValueError("No SOLID / 3DFACE entity found in the DXF file.")

    components = _split_components(points, faces, labels)
    if logger is not None:
        logger.info(f"Found {len(components)} connected components (face groups)")
    # One pass over the whole file tells which components are manifold.
    n_boundary, n_non_manifold = _edge_statistics(
        faces, len(points), labels[faces[:, 0]], len(components)
    )

    meshes: list[MeshWithAttributes] = []
    for comp_id, mesh in enumerate(components):
        if mesh.n_faces < min_face_count:
            if logger is not None:
                logger.critical(f"Issue with #{comp_id}!")
            continue
        if n_boundary[comp_id] or n_non_manifold[comp_id]:
            if logger is not None:
                logger.info(f"Issue: Non manifold connected component #{comp_id}!")
            if repair:
                if logger is not None:
                    logger.info(f"Trying to repair non manifold connected component #{comp_id}!")
                    logger.info(diagnose_mesh(mesh))
                mesh = repair_mesh(mesh, min_face_count)
                if logger is not None:
                    if diagnose_mesh(mesh)["is_manifold"]:
                        logger.info(f"✅ Success repair for connected component #{comp_id}!")
                    else:
                        logger.info(f"❌ Failure repair for connected component #{comp_id}!")
        meshes.append(mesh)

    meshes.sort(key=lambda m: m.n_faces, reverse=True)
    if use_pyvista and HAS_PYVISTA:
        return [mesh.to_pyvista() for mesh in meshes]
    return list(meshes)
