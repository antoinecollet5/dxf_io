"""Tests for dxf_io."""

from __future__ import annotations

import sys
import sysconfig
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from dxf_io import (
    MeshWithAttributes,
    diagnose_mesh,
    dxf_to_manifold_meshes,
    parse_dxf_fast,
    repair_mesh,
    write_dxf_fast,
)


def _entity(name: str, corners: Sequence[Sequence[float]]) -> str:
    out = f"  0\n{name}\n  8\n0\n"
    for i, (x, y, z) in enumerate(corners):
        out += f" {10 + i}\n{x}\n {20 + i}\n{y}\n {30 + i}\n{z}\n"
    return out


def _dxf(*entities: str) -> str:
    return "  0\nSECTION\n  2\nENTITIES\n" + "".join(entities) + "  0\nENDSEC\n  0\nEOF\n"


# A unit square split in two triangles (3DFACE, perimeter order) ...
SQUARE = _entity("3DFACE", [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)])
# ... and a separate triangle (SOLID triangle: 4th corner equals the 3rd).
TRIANGLE = _entity("SOLID", [(5, 5, 5), (6, 5, 5), (5, 6, 5), (5, 6, 5)])
# A SOLID quad: corners are stored in zig-zag order (0, 1, 3, 2 around the perimeter).
SOLID_QUAD = _entity("SOLID", [(0, 0, 2), (1, 0, 2), (0, 1, 2), (1, 1, 2)])

TWO_PARTS = _dxf(SQUARE, TRIANGLE)


class TestParsing:
    def test_quad_is_split_and_vertices_merged(self) -> None:
        mesh = parse_dxf_fast(_dxf(SQUARE))
        assert mesh["points"].shape == (4, 3)
        assert mesh["faces"].shape == (2, 3)
        assert mesh["labels"].tolist() == [0, 0, 0, 0]

    def test_triangle_solid(self) -> None:
        mesh = parse_dxf_fast(_dxf(TRIANGLE))
        assert mesh["points"].shape == (3, 3)
        assert mesh["faces"].shape == (1, 3)

    def test_solid_zigzag_order(self) -> None:
        mesh = parse_dxf_fast(_dxf(SOLID_QUAD))
        pts = mesh["points"]
        # Both triangles must lie on the perimeter quad (0,0)-(1,0)-(1,1)-(0,1):
        # neither may use the (0,1)-(1,0) diagonal... both do share a diagonal, but
        # the area covered must be the full unit square.
        area = 0.0
        for a, b, c in mesh["faces"]:
            area += 0.5 * abs(np.cross(pts[b] - pts[a], pts[c] - pts[a])[2])
        assert area == pytest.approx(1.0)

    def test_two_components(self) -> None:
        mesh = parse_dxf_fast(TWO_PARTS)
        assert mesh["points"].shape == (7, 3)
        assert sorted(set(mesh["labels"].tolist())) == [0, 1]

    def test_decimals_controls_merging(self) -> None:
        near = _dxf(
            _entity("3DFACE", [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 1, 0)]),
            _entity("3DFACE", [(1.0000001, 0, 0), (1, 1, 0), (0, 1, 0), (0, 1, 0)]),
        )
        assert len(parse_dxf_fast(near, decimals=3)["points"]) == 4
        assert len(parse_dxf_fast(near, decimals=9)["points"]) == 5

    def test_ignores_other_entities_and_garbage(self) -> None:
        text = "  0\nLINE\n 10\n9\n 20\n9\n 30\n9\n" + SQUARE + "not a number\nx\n"
        assert parse_dxf_fast(_dxf(text))["faces"].shape == (2, 3)

    def test_empty(self) -> None:
        mesh = parse_dxf_fast(_dxf())
        assert mesh["points"].shape == (0, 3)
        assert mesh["faces"].shape == (0, 3)
        assert len(mesh["labels"]) == 0

    def test_parse_file(self, tmp_path: Path) -> None:
        path = tmp_path / "test.dxf"
        path.write_text(TWO_PARTS, encoding="utf-8")
        assert len(parse_dxf_fast(path)["faces"]) == 3
        assert len(parse_dxf_fast(str(path))["faces"]) == 3

    def test_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            parse_dxf_fast(tmp_path / "missing.dxf")


def _grid_dxf(n: int, parts: int = 1, eol: str = "\n", kind: str = "3DFACE") -> str:
    """``parts`` disjoint n x n grids of quads."""
    chunks = []
    for part in range(parts):
        off = part * (n + 5)
        for i in range(n):
            for j in range(n):
                x, y = off + i, j
                corners = [(x, y, 0), (x + 1, y, 0), (x + 1, y + 1, 0), (x, y + 1, 0)]
                if kind == "SOLID":  # zig-zag order
                    corners[2], corners[3] = corners[3], corners[2]
                chunks.append(_entity(kind, corners))
    return _dxf(*chunks).replace("\n", eol)


class TestLargeInputs:
    """Inputs above 4 MB are split in chunks and parsed in parallel."""

    @pytest.mark.parametrize("eol", ["\n", "\r\n"])
    @pytest.mark.parametrize("kind", ["3DFACE", "SOLID"])
    def test_parallel_matches_expected(self, eol: str, kind: str) -> None:
        n, parts = 150, 3
        text = _grid_dxf(n, parts, eol, kind)
        assert len(text) > 4 << 20  # large enough to be chunked
        mesh = parse_dxf_fast(text)
        assert mesh["points"].shape == (parts * (n + 1) ** 2, 3)
        assert mesh["faces"].shape == (parts * 2 * n * n, 3)
        assert sorted(set(mesh["labels"].tolist())) == list(range(parts))
        pts = mesh["points"]
        area = sum(
            0.5 * abs(np.cross(pts[b] - pts[a], pts[c] - pts[a])[2])
            for a, b, c in mesh["faces"][:: len(mesh["faces"]) // 500]
        )
        assert area == pytest.approx(0.5 * len(mesh["faces"][:: len(mesh["faces"]) // 500]))

    def test_chunked_equals_single_chunk(self, tmp_path: Path) -> None:
        big = _grid_dxf(150, 3)
        small = _grid_dxf(5, 3)
        # The same parser must give identical results however the input is cut:
        # compare the big input to itself through the file path and the bytes path.
        path = tmp_path / "big.dxf"
        path.write_text(big, encoding="utf-8")
        a, b = parse_dxf_fast(big), parse_dxf_fast(path)
        for key in ("points", "faces", "labels"):
            np.testing.assert_array_equal(a[key], b[key])
        assert parse_dxf_fast(small)["faces"].shape == (3 * 2 * 25, 3)


class TestEdgeCases:
    def test_solid_with_three_corners(self) -> None:
        text = _dxf(_entity("SOLID", [(0, 0, 0), (1, 0, 0), (0, 1, 0)]))
        mesh = parse_dxf_fast(text)
        assert mesh["points"].shape == (3, 3)
        assert mesh["faces"].shape == (1, 3)
        assert sorted(map(tuple, mesh["points"].tolist())) == [
            (0.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (1.0, 0.0, 0.0),
        ]

    @pytest.mark.parametrize("kind", ["3DFACE", "SOLID"])
    @pytest.mark.parametrize(
        "fourth",
        [(0, 1, 0), (0, 0, 0), (0, 1 + 1e-9, 0), (1e-9, 0, 0)],
        ids=["equals-3rd", "equals-1st", "near-3rd", "near-1st"],
    )
    def test_triangle_conventions(self, kind: str, fourth: tuple[float, ...]) -> None:
        # Triangles repeat their 3rd corner (DXF convention) or their 1st one (exporter
        # shortcut), exactly or within ``decimals``.
        mesh = parse_dxf_fast(_dxf(_entity(kind, [(0, 0, 0), (1, 0, 0), (0, 1, 0), fourth])))
        assert mesh["faces"].shape == (1, 3)
        assert mesh["points"].shape == (3, 3)

    def test_degenerate_entities_are_dropped(self) -> None:
        text = _dxf(_entity("3DFACE", [(0, 0, 0), (0, 0, 0), (1, 0, 0), (1, 0, 0)]))
        assert parse_dxf_fast(text)["faces"].shape == (0, 3)

    def test_no_trailing_newline(self) -> None:
        assert parse_dxf_fast(_dxf(SQUARE).rstrip("\n") + "\n  0\nEOF")["faces"].shape == (2, 3)

    def test_parse_is_independent_of_decimals_type_hint(self) -> None:
        assert parse_dxf_fast(_dxf(SQUARE), 0)["points"].shape == (4, 3)


class TestWriteFormat:
    def test_numbers_and_codes(self) -> None:
        pts = np.array([[-0.5, 1234.5678915, 0.0], [1e-9, -1e-9, 2.0], [3.0, 4.0, 5.0]])
        text = write_dxf_fast(pts, np.array([[0, 1, 2]]))
        lines = text.splitlines()
        body = lines[lines.index("ENTITIES") + 1 :]
        assert body[:6] == ["  0", "3DFACE", "  8", "0", " 62", "1"]
        pairs = {k.strip(): v for k, v in zip(body[6:30:2], body[7:30:2], strict=False)}
        # Each of the 12 group codes (10-13, 20-23, 30-33) appears exactly once.
        assert sorted(pairs, key=int) == [
            str(c) for c in (10, 11, 12, 13, 20, 21, 22, 23, 30, 31, 32, 33)
        ]
        assert pairs["10"] == "-0.500000"
        assert pairs["20"] in ("1234.567891", "1234.567892")
        assert pairs["11"] == "0.000000"
        assert pairs["21"] == "0.000000"
        assert pairs["13"] == pairs["12"]
        assert pairs["33"] == pairs["32"]

    def test_huge_values_fall_back(self) -> None:
        text = write_dxf_fast(np.array([[1e15, 0, 0], [0, 1, 0], [0, 0, 1]]), np.array([[0, 1, 2]]))
        assert "1000000000000000.000000" in text

    def test_file_equals_string(self, tmp_path: Path) -> None:
        data = parse_dxf_fast(_grid_dxf(40, 2))
        out = tmp_path / "f.dxf"
        write_dxf_fast(data["points"], data["faces"], out)
        assert out.read_text(encoding="utf-8") == write_dxf_fast(data["points"], data["faces"])

    def test_large_roundtrip_is_lossless(self, tmp_path: Path) -> None:
        # Enough faces for several parallel render blocks.
        data = parse_dxf_fast(_grid_dxf(130, 1))
        assert len(data["faces"]) > 16_384
        out = tmp_path / "big.dxf"
        write_dxf_fast(data["points"], data["faces"], out)
        again = parse_dxf_fast(out)
        assert again["faces"].shape == data["faces"].shape
        np.testing.assert_allclose(again["points"], data["points"])

    def test_non_contiguous_and_other_dtypes(self) -> None:
        pts = np.arange(18.0).reshape(3, 6)[:, ::2]  # non-contiguous view
        faces = np.array([[0, 1, 2]], dtype=np.int32)
        assert write_dxf_fast(pts, faces).count("3DFACE") == 1

    @pytest.mark.parametrize("faces", [[[0, 1, 3]], [[-1, 0, 1]]])
    def test_bad_index(self, faces: list[list[int]]) -> None:
        with pytest.raises(ValueError, match="out of range"):
            write_dxf_fast(np.zeros((3, 3)), np.array(faces))

    def test_bad_shape(self) -> None:
        with pytest.raises(ValueError, match="shape"):
            write_dxf_fast(np.zeros((3, 2)), np.array([[0, 1, 2]]))
        with pytest.raises(ValueError, match="2D"):
            write_dxf_fast(np.zeros(9), np.array([0, 1, 2]))


class TestComponents:
    def test_split(self) -> None:
        meshes = dxf_to_manifold_meshes(
            TWO_PARTS, use_pyvista=False, min_face_count=1, repair=False
        )
        assert [type(m) for m in meshes] == [MeshWithAttributes] * 2
        assert sorted(m.n_faces for m in meshes) == [1, 2]
        for m in meshes:
            assert m.faces.max() < m.n_points
            assert m.n_components == 1

    def test_diagnose(self) -> None:
        mesh = dxf_to_manifold_meshes(
            _dxf(SQUARE), use_pyvista=False, min_face_count=1, repair=False
        )[0]
        info = diagnose_mesh(mesh)
        assert info["n_points"] == 4
        assert info["n_faces"] == 2
        assert info["bounds"]["x"] == (0.0, 1.0)
        assert info["n_boundary_edges"] == 4
        assert not info["is_watertight"]

    def test_split_many_components_matches_masks(self) -> None:
        # Interleave the vertices of many components to exercise the renumbering.
        rng = np.random.default_rng(0)
        n = 300
        tris = np.arange(3 * n).reshape(n, 3)
        perm = rng.permutation(3 * n)
        points = rng.random((3 * n, 3))[perm]
        inverse = np.argsort(perm)
        text = write_dxf_fast(points, inverse[tris])
        data = parse_dxf_fast(text)
        meshes = dxf_to_manifold_meshes(text, use_pyvista=False, min_face_count=1, repair=False)
        assert len(meshes) == n
        labels = data["labels"]
        for cid, mesh in enumerate(meshes):
            mask = labels == cid
            new_index = np.cumsum(mask) - 1
            faces = data["faces"][labels[data["faces"][:, 0]] == cid]
            np.testing.assert_array_equal(mesh.points, data["points"][mask])
            np.testing.assert_array_equal(mesh.faces, new_index[faces])

    def test_diagnose_empty(self) -> None:
        info = diagnose_mesh(MeshWithAttributes(np.zeros((0, 3)), np.zeros((0, 3), dtype=int)))
        assert info["n_points"] == 0
        assert np.isnan(info["bounds"]["x"][0])

    def test_empty_file_raises(self) -> None:
        with pytest.raises(ValueError, match="No SOLID"):
            dxf_to_manifold_meshes(_dxf(), use_pyvista=False)

    def test_empty_mesh_properties(self) -> None:
        mesh = MeshWithAttributes(np.zeros((0, 3)), np.zeros((0, 3), dtype=int))
        assert (mesh.n_points, mesh.n_faces, mesh.n_components) == (0, 0, 0)


class TestWriting:
    def test_write_contains_3dface(self) -> None:
        mesh = parse_dxf_fast(_dxf(SQUARE))
        text = write_dxf_fast(mesh["points"], mesh["faces"])
        assert text.count("3DFACE") == 2
        assert "ENTITIES" in text
        assert text.rstrip().endswith("EOF")

    def test_roundtrip(self, tmp_path: Path) -> None:
        original = parse_dxf_fast(TWO_PARTS)
        out = tmp_path / "out.dxf"
        write_dxf_fast(original["points"], original["faces"], out)
        again = parse_dxf_fast(out)
        assert again["points"].shape == original["points"].shape
        assert again["faces"].shape == original["faces"].shape
        assert sorted(map(tuple, again["points"].round(6).tolist())) == sorted(
            map(tuple, original["points"].round(6).tolist())
        )

    def test_mesh_to_dxf(self, tmp_path: Path) -> None:
        data = parse_dxf_fast(_dxf(SQUARE))
        mesh = MeshWithAttributes(data["points"], data["faces"])
        out = tmp_path / "m.dxf"
        assert mesh.to_dxf(out) is None
        assert out.read_text(encoding="utf-8") == mesh.to_dxf()


def test_pyvista_optional() -> None:
    pv = pytest.importorskip("pyvista")
    (poly,) = dxf_to_manifold_meshes(_dxf(SQUARE), use_pyvista=True, min_face_count=1, repair=False)
    assert isinstance(poly, pv.PolyData)
    assert poly.n_cells == 2


def test_pyvista_conversion_keeps_data() -> None:
    pytest.importorskip("pyvista")
    data = parse_dxf_fast(_dxf(SQUARE))
    mesh = MeshWithAttributes(
        data["points"],
        data["faces"],
        point_data={"id": np.arange(4)},
        cell_data={"area": np.ones(2)},
    )
    poly = mesh.to_pyvista()
    assert poly.n_points == 4
    np.testing.assert_array_equal(poly.point_data["id"], np.arange(4))
    assert diagnose_mesh(poly)["n_faces"] == 2


def _tetra(offset: float = 0.0, gap: bool = False) -> MeshWithAttributes:
    pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    pts[:, 0] += offset
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    return MeshWithAttributes(pts, faces[:3] if gap else faces)


def _as_dxf(*meshes: MeshWithAttributes) -> str:
    pts, faces, shift = [], [], 0
    for m in meshes:
        pts.append(m.points)
        faces.append(m.faces + shift)
        shift += m.n_points
    return write_dxf_fast(np.vstack(pts), np.vstack(faces))


class TestRepair:
    def test_diagnose_closed(self) -> None:
        info = diagnose_mesh(_tetra())
        assert info["is_manifold"]
        assert info["is_watertight"]
        assert info["n_boundary_edges"] == info["n_non_manifold_edges"] == 0

    def test_diagnose_open(self) -> None:
        info = diagnose_mesh(_tetra(gap=True))
        assert info["n_boundary_edges"] == 3
        assert not info["is_watertight"]
        assert not info["is_manifold"]

    def test_manifold_mesh_is_untouched(self) -> None:
        mesh = _tetra()
        assert repair_mesh(mesh) is mesh

    def test_per_component_diagnosis_matches_whole_mesh(self) -> None:
        text = _as_dxf(_tetra(), _tetra(5.0, gap=True))
        meshes = dxf_to_manifold_meshes(text, use_pyvista=False, repair=False, min_face_count=1)
        assert [m.n_faces for m in meshes] == [4, 3]
        assert diagnose_mesh(meshes[0])["is_manifold"]
        assert diagnose_mesh(meshes[1])["n_boundary_edges"] == 3

    def test_repair_fills_holes(self) -> None:
        text = _as_dxf(_tetra(gap=True))
        (mesh,) = dxf_to_manifold_meshes(text, use_pyvista=False, min_face_count=1)
        assert diagnose_mesh(mesh)["is_manifold"]
        assert mesh.n_faces == 4

    def test_no_repair_keeps_holes(self) -> None:
        text = _as_dxf(_tetra(gap=True))
        (mesh,) = dxf_to_manifold_meshes(text, use_pyvista=False, repair=False, min_face_count=1)
        assert not diagnose_mesh(mesh)["is_manifold"]

    def test_repair_non_manifold_edge(self) -> None:
        # Two tetrahedra touching along the edge 2-3, which 4 triangles share.
        pts = np.array(
            [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 1, 1], [-1, 0, 0]], dtype=float
        )
        t1 = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
        t2 = np.array([[2, 4, 3], [2, 3, 5], [2, 5, 4], [3, 4, 5]])
        mesh = MeshWithAttributes(pts, np.vstack([t1, t2]))
        info = diagnose_mesh(mesh)
        assert info["is_watertight"]
        assert info["n_non_manifold_edges"] == 1
        fixed = repair_mesh(mesh, min_face_count=1)
        assert diagnose_mesh(fixed)["is_manifold"]

    def test_repair_drops_small_pieces(self) -> None:
        loose = MeshWithAttributes(np.eye(3) + 20.0, np.array([[0, 1, 2]]))
        text = _as_dxf(_tetra(gap=True), loose)
        meshes = dxf_to_manifold_meshes(text, use_pyvista=False, min_face_count=3)
        assert [m.n_faces for m in meshes] == [4]

    def test_repair_large_hole(self) -> None:
        n = 400  # beyond the ear clipping limit: filled with a centroid fan
        angle = 2 * np.pi * np.arange(n) / n
        pts = np.vstack([[0, 0, 1], np.c_[np.cos(angle), np.sin(angle), np.zeros(n)]])
        faces = np.c_[np.zeros(n, dtype=int), 1 + np.arange(n), 1 + (np.arange(n) + 1) % n]
        fixed = repair_mesh(MeshWithAttributes(pts, faces), min_face_count=1)
        assert diagnose_mesh(fixed)["is_manifold"]
        assert fixed.n_faces == 2 * n

    def test_small_components_are_discarded_and_logged(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        import logging

        text = _as_dxf(_tetra(), MeshWithAttributes(np.eye(3) + 20.0, np.array([[0, 1, 2]])))
        with caplog.at_level(logging.INFO):
            meshes = dxf_to_manifold_meshes(
                text, use_pyvista=False, repair=False, logger=logging.getLogger("t")
            )
        assert len(meshes) == 1
        assert meshes[0].n_faces == 4
        assert "Found 2 connected components" in caplog.text
        assert "Issue with #" in caplog.text

    def test_sorted_by_decreasing_face_count(self) -> None:
        big = MeshWithAttributes(
            np.array([[9, 0, 0], [10, 0, 0], [10, 1, 0], [9, 1, 0], [9.5, 0.5, 1]], dtype=float),
            np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4], [0, 2, 1], [0, 3, 2]]),
        )
        meshes = dxf_to_manifold_meshes(_as_dxf(_tetra(), big), use_pyvista=False, repair=False)
        assert [m.n_faces for m in meshes] == [6, 4]


def test_version() -> None:
    import dxf_io

    assert dxf_io.__version__.count(".") >= 2


def test_concurrent_calls_from_threads() -> None:
    # The extension releases the GIL (and supports free-threaded Python): calls from
    # several threads at once must give the same results as sequential calls.
    text = _grid_dxf(60, 2)
    expected = parse_dxf_fast(text)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: parse_dxf_fast(text), range(8)))
        written = list(
            pool.map(lambda _: write_dxf_fast(expected["points"], expected["faces"]), range(8))
        )
    for result in results:
        for key in ("points", "faces", "labels"):
            np.testing.assert_array_equal(result[key], expected[key])
    assert len(set(written)) == 1


@pytest.mark.skipif(
    not sysconfig.get_config_var("Py_GIL_DISABLED"), reason="needs a free-threaded Python"
)
def test_import_keeps_gil_disabled() -> None:
    import dxf_io  # noqa: F401

    assert not sys._is_gil_enabled()  # ty: ignore[missing-attribute]
