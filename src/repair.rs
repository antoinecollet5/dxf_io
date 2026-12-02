//! Triangle mesh repair: make a mesh manifold (no edge used by one or by three or more
//! triangles) by removing the offending triangles and filling the holes.
//!
//! The steps are:
//!
//! 1. drop degenerate triangles (a repeated vertex) and duplicated triangles;
//! 2. drop the triangles that own an edge shared by three triangles or more;
//! 3. drop the connected pieces of fewer than `min_faces` triangles;
//! 4. trace the boundary loops (hole outlines) and fill each of them, by ear clipping for
//!    small holes and with a fan around the loop centroid otherwise.
//!
//! The filling triangles are oriented consistently with the surrounding mesh, and never
//! create an edge that already exists, so filling a hole cannot create a non-manifold
//! edge.

use rustc_hash::{FxHashMap, FxHashSet};

/// Holes with more vertices than this are filled with a centroid fan instead of ear
/// clipping, which costs O(n^3) in the worst case.
const MAX_EAR_CLIPPING: usize = 256;

#[inline]
fn edge_key(a: u32, b: u32) -> u64 {
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    (u64::from(lo) << 32) | u64::from(hi)
}

/// How many triangles use an edge, and the first two of them.
#[derive(Clone, Copy)]
struct EdgeInfo {
    count: u32,
    f0: u32,
    f1: u32,
}

type Edges = FxHashMap<u64, EdgeInfo>;

fn build_edges(faces: &[[u32; 3]]) -> Edges {
    let mut edges: Edges =
        FxHashMap::with_capacity_and_hasher(faces.len() * 3 / 2, Default::default());
    for (f, tri) in faces.iter().enumerate() {
        for k in 0..3 {
            let info = edges
                .entry(edge_key(tri[k], tri[(k + 1) % 3]))
                .or_insert(EdgeInfo {
                    count: 0,
                    f0: f as u32,
                    f1: 0,
                });
            info.count += 1;
            if info.count == 2 {
                info.f1 = f as u32;
            }
        }
    }
    edges
}

/// Number of `(boundary, non-manifold)` edges.
#[cfg(test)]
fn edge_statistics(faces: &[[u32; 3]]) -> (usize, usize) {
    let edges = build_edges(faces);
    let boundary = edges.values().filter(|e| e.count == 1).count();
    let non_manifold = edges.values().filter(|e| e.count > 2).count();
    (boundary, non_manifold)
}

/// The corner of `tri` that is neither `a` nor `b`.
fn third(tri: &[u32; 3], a: u32, b: u32) -> u32 {
    *tri.iter().find(|&&v| v != a && v != b).unwrap_or(&tri[0])
}

fn find(parent: &mut [u32], mut x: usize) -> usize {
    while parent[x] as usize != x {
        parent[x] = parent[parent[x] as usize];
        x = parent[x] as usize;
    }
    x
}

/// Steps 1 to 3.
fn clean(faces: &[[u32; 3]], min_faces: usize) -> Vec<[u32; 3]> {
    let mut seen: FxHashSet<[u32; 3]> = FxHashSet::default();
    let mut kept: Vec<[u32; 3]> = faces
        .iter()
        .copied()
        .filter(|t| t[0] != t[1] && t[1] != t[2] && t[0] != t[2])
        .filter(|t| {
            let mut key = *t;
            key.sort_unstable();
            seen.insert(key)
        })
        .collect();

    let edges = build_edges(&kept);
    kept.retain(|t| (0..3).all(|k| edges[&edge_key(t[k], t[(k + 1) % 3])].count <= 2));

    if min_faces > 1 {
        // Pieces are connected through shared edges: triangles that merely touch at a
        // vertex belong to different pieces.
        let edges = build_edges(&kept);
        let mut parent: Vec<u32> = (0..kept.len() as u32).collect();
        for info in edges.values().filter(|e| e.count == 2) {
            let (a, b) = (
                find(&mut parent, info.f0 as usize),
                find(&mut parent, info.f1 as usize),
            );
            if a != b {
                parent[b] = a as u32;
            }
        }
        let mut size = vec![0usize; kept.len()];
        for f in 0..kept.len() {
            size[find(&mut parent, f)] += 1;
        }
        let mut f = 0;
        kept.retain(|_| {
            let keep = size[find(&mut parent, f)] >= min_faces;
            f += 1;
            keep
        });
    }
    kept
}

#[inline]
fn pt(points: &[f64], i: u32) -> [f64; 3] {
    let p = i as usize * 3;
    [points[p], points[p + 1], points[p + 2]]
}

#[inline]
fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Area-weighted normal of a polygon (Newell's method).
fn newell_normal(points: &[f64], poly: &[u32]) -> [f64; 3] {
    let mut n = [0.0; 3];
    for k in 0..poly.len() {
        let c = cross(pt(points, poly[k]), pt(points, poly[(k + 1) % poly.len()]));
        n = [n[0] + c[0], n[1] + c[1], n[2] + c[2]];
    }
    n
}

/// Fill a polygon with a fan around a new vertex placed at its centroid.
fn centroid_fan(points: &mut Vec<f64>, faces: &mut Vec<[u32; 3]>, poly: &[u32]) {
    let mut c = [0.0; 3];
    for &v in poly {
        let p = pt(points, v);
        c = [c[0] + p[0], c[1] + p[1], c[2] + p[2]];
    }
    let n = poly.len() as f64;
    let new = (points.len() / 3) as u32;
    points.extend_from_slice(&[c[0] / n, c[1] / n, c[2] / n]);
    for i in 0..poly.len() {
        faces.push([poly[i], poly[(i + 1) % poly.len()], new]);
    }
}

/// Cut a closed outline that visits a vertex several times (a hole touching itself)
/// into simple outlines, which are filled independently.
fn split_simple(poly: &[u32]) -> Vec<Vec<u32>> {
    let mut out = Vec::new();
    let mut stack: Vec<u32> = Vec::with_capacity(poly.len());
    let mut position: FxHashMap<u32, usize> = FxHashMap::default();
    for &v in poly {
        if let Some(&i) = position.get(&v) {
            let cycle = stack.split_off(i + 1);
            for w in &cycle {
                position.remove(w);
            }
            // `cycle` is v's successors up to the last vertex before the repeat.
            let mut sub = Vec::with_capacity(cycle.len() + 1);
            sub.push(v);
            sub.extend(cycle);
            out.push(sub);
        } else {
            position.insert(v, stack.len());
            stack.push(v);
        }
    }
    out.push(stack);
    out
}

/// Fill the hole whose outline is `poly`, listed in the direction of the new triangles.
fn fill_loop(
    points: &mut Vec<f64>,
    faces: &mut Vec<[u32; 3]>,
    edges: &Edges,
    added: &mut FxHashSet<u64>,
    poly: &[u32],
) {
    if poly.len() < 3 {
        return;
    }
    if poly.len() == 3 {
        faces.push([poly[0], poly[1], poly[2]]);
        return;
    }
    let normal = newell_normal(points, poly);
    if poly.len() > MAX_EAR_CLIPPING || dot(normal, normal) == 0.0 {
        centroid_fan(points, faces, poly);
        return;
    }

    let mut idx: Vec<u32> = poly.to_vec();
    while idx.len() > 3 {
        let m = idx.len();
        let mut best: Option<(usize, f64)> = None;
        for i in 0..m {
            let (a, b, c) = (idx[(i + m - 1) % m], idx[i], idx[(i + 1) % m]);
            let (pa, pb, pc) = (pt(points, a), pt(points, b), pt(points, c));
            // Convex corner, seen from the polygon normal.
            if dot(cross(sub(pb, pa), sub(pc, pb)), normal) <= 0.0 {
                continue;
            }
            let diag = edge_key(a, c);
            if edges.contains_key(&diag) || added.contains(&diag) {
                continue;
            }
            // No other vertex of the polygon inside the ear.
            let inside = idx.iter().any(|&v| {
                if v == a || v == b || v == c {
                    return false;
                }
                let p = pt(points, v);
                dot(cross(sub(pb, pa), sub(p, pa)), normal) >= 0.0
                    && dot(cross(sub(pc, pb), sub(p, pb)), normal) >= 0.0
                    && dot(cross(sub(pa, pc), sub(p, pc)), normal) >= 0.0
            });
            if inside {
                continue;
            }
            let d = sub(pc, pa);
            let len2 = dot(d, d);
            if best.is_none_or(|(_, l)| len2 < l) {
                best = Some((i, len2));
            }
        }
        let Some((i, _)) = best else {
            centroid_fan(points, faces, &idx);
            return;
        };
        let (a, b, c) = (idx[(i + m - 1) % m], idx[i], idx[(i + 1) % m]);
        faces.push([a, b, c]);
        added.insert(edge_key(a, c));
        idx.remove(i);
    }
    faces.push([idx[0], idx[1], idx[2]]);
}

/// Step 4: fill every boundary loop.
fn fill_holes(points: &mut Vec<f64>, faces: &mut Vec<[u32; 3]>) {
    let edges = build_edges(faces);
    let mut boundary: Vec<u64> = edges
        .iter()
        .filter(|(_, e)| e.count == 1)
        .map(|(&k, _)| k)
        .collect();
    boundary.sort_unstable();
    let n_boundary = boundary.len();

    let mut visited: FxHashSet<u64> = FxHashSet::default();
    let mut added: FxHashSet<u64> = FxHashSet::default();
    let mut new_faces: Vec<[u32; 3]> = Vec::new();

    for &start in &boundary {
        if visited.contains(&start) {
            continue;
        }
        // The boundary edge, as it is traversed by its only triangle: `u -> v`. The
        // hole is filled by a triangle that traverses it as `v -> u`.
        let f = edges[&start].f0 as usize;
        let tri = faces[f];
        let Some(k) = (0..3).find(|&k| edge_key(tri[k], tri[(k + 1) % 3]) == start) else {
            continue;
        };
        let (u, v) = (tri[k], tri[(k + 1) % 3]);

        let mut poly = vec![v];
        let (mut tail, mut head) = (v, u);
        let mut face = f;
        let mut w = third(&tri, u, v);
        let mut closed = false;
        for _ in 0..=n_boundary {
            visited.insert(edge_key(tail, head));
            // Next edge of the loop leaves `head`: turn around `head`, through the
            // triangles, until a boundary edge is met.
            let mut t = None;
            for _ in 0..=faces.len() {
                let info = edges[&edge_key(head, w)];
                if info.count == 1 {
                    t = Some(w);
                    break;
                }
                let g = if info.f0 as usize == face {
                    info.f1
                } else {
                    info.f0
                } as usize;
                w = third(&faces[g], head, w);
                face = g;
            }
            let Some(t) = t else { break };
            if edge_key(head, t) == start {
                closed = true;
                break;
            }
            poly.push(head);
            w = third(&faces[face], head, t);
            (tail, head) = (head, t);
        }
        if closed {
            for simple in split_simple(&poly) {
                fill_loop(points, &mut new_faces, &edges, &mut added, &simple);
            }
        }
    }
    faces.extend(new_faces);
}

/// Repair a triangle mesh. `points` is flat ``(N, 3)``, `faces` flat ``(M, 3)``.
///
/// Returns the new flat points and faces; the vertices that are not used any more are
/// dropped and the others renumbered in their original order, followed by the vertices
/// created to fill holes.
pub fn repair(points: &[f64], faces: &[i64], min_faces: usize) -> (Vec<f64>, Vec<i64>) {
    let tris: Vec<[u32; 3]> = faces
        .as_chunks::<3>()
        .0
        .iter()
        .map(|t| [t[0] as u32, t[1] as u32, t[2] as u32])
        .collect();
    let mut tris = clean(&tris, min_faces);
    let mut pts = points.to_vec();
    fill_holes(&mut pts, &mut tris);

    // Drop the unused vertices.
    let mut remap = vec![u32::MAX; pts.len() / 3];
    let mut out_points = Vec::with_capacity(pts.len());
    for t in &tris {
        for &v in t {
            if remap[v as usize] == u32::MAX {
                remap[v as usize] = 0;
            }
        }
    }
    let mut next = 0u32;
    for (i, r) in remap.iter_mut().enumerate() {
        if *r != u32::MAX {
            *r = next;
            next += 1;
            out_points.extend_from_slice(&pts[i * 3..i * 3 + 3]);
        }
    }
    let out_faces = tris
        .iter()
        .flat_map(|t| t.iter().map(|&v| i64::from(remap[v as usize])))
        .collect();
    (out_points, out_faces)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to_tris(faces: &[i64]) -> Vec<[u32; 3]> {
        faces
            .as_chunks::<3>()
            .0
            .iter()
            .map(|t| [t[0] as u32, t[1] as u32, t[2] as u32])
            .collect()
    }

    fn tetra(offset: f64) -> (Vec<f64>, Vec<i64>) {
        let pts = vec![
            offset,
            0.0,
            0.0,
            offset + 1.0,
            0.0,
            0.0,
            offset,
            1.0,
            0.0,
            offset,
            0.0,
            1.0,
        ];
        (pts, vec![0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3])
    }

    fn assert_manifold(faces: &[i64]) {
        assert_eq!(edge_statistics(&to_tris(faces)), (0, 0));
    }

    #[test]
    fn manifold_mesh_is_unchanged() {
        let (p, f) = tetra(0.0);
        let (p2, f2) = repair(&p, &f, 4);
        assert_eq!((p2, f2), (p, f));
    }

    #[test]
    fn triangular_hole_is_filled() {
        let (p, f) = tetra(0.0);
        let (p2, f2) = repair(&p, &f[..9], 1);
        assert_eq!(f2.len() / 3, 4);
        assert_eq!(p2.len() / 3, 4);
        assert_manifold(&f2);
    }

    #[test]
    fn polygonal_hole_is_filled_by_ear_clipping() {
        // A square pyramid (apex 4) whose square base is missing.
        let p = vec![
            0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.5, 0.5, 1.0,
        ];
        let f = vec![0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4];
        let (p2, f2) = repair(&p, &f, 1);
        assert_eq!(f2.len() / 3, 6);
        assert_eq!(p2.len() / 3, 5); // no vertex added
        assert_manifold(&f2);
    }

    #[test]
    fn large_hole_uses_a_centroid_fan() {
        // A cone of n triangles around the apex, open at the base.
        let n = MAX_EAR_CLIPPING + 10;
        let mut p = vec![0.0, 0.0, 1.0];
        let mut f = Vec::new();
        for i in 0..n {
            let a = std::f64::consts::TAU * i as f64 / n as f64;
            p.extend_from_slice(&[a.cos(), a.sin(), 0.0]);
            f.extend_from_slice(&[0, 1 + i as i64, 1 + ((i + 1) % n) as i64]);
        }
        let (p2, f2) = repair(&p, &f, 1);
        assert_eq!(f2.len() / 3, 2 * n);
        assert_eq!(p2.len() / 3, n + 2);
        assert_manifold(&f2);
    }

    #[test]
    fn non_manifold_edge_is_removed_and_filled() {
        // Two tetrahedra sharing the edge 2-3.
        let p = vec![
            0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, -1.0, 1.0, 1.0, -1.0, 0.0,
            0.0,
        ];
        let f = vec![
            0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3, 2, 4, 3, 2, 3, 5, 2, 5, 4, 3, 4, 5,
        ];
        assert_eq!(edge_statistics(&to_tris(&f)).1, 1);
        let (_, f2) = repair(&p, &f, 1);
        assert_manifold(&f2);
    }

    #[test]
    fn degenerate_and_duplicated_triangles_are_dropped() {
        let (p, mut f) = tetra(0.0);
        f.extend_from_slice(&[0, 0, 1]);
        f.extend_from_slice(&[1, 0, 2]); // same vertices as the first triangle
        let (_, f2) = repair(&p, &f, 1);
        assert_eq!(f2.len() / 3, 4);
        assert_manifold(&f2);
    }

    #[test]
    fn small_pieces_are_removed() {
        let (mut p, mut f) = tetra(0.0);
        let (p2, f2) = tetra(10.0);
        f.extend(f2[..6].iter().map(|v| v + 4)); // two loose triangles
        p.extend(p2);
        let (p3, f3) = repair(&p, &f, 4);
        assert_eq!(f3.len() / 3, 4);
        assert_eq!(p3.len() / 3, 4);
    }

    #[test]
    fn split_simple_cuts_repeated_vertices() {
        let parts = split_simple(&[1, 2, 3, 4, 2, 5, 6]);
        assert_eq!(parts, vec![vec![2, 3, 4], vec![1, 2, 5, 6]]);
    }

    #[test]
    fn pieces_touching_at_a_vertex_are_separate() {
        let (mut p, mut f) = tetra(0.0);
        // A lone triangle that shares the vertex 0 with the tetrahedron, but no edge.
        p.extend_from_slice(&[0.0, 0.0, 5.0, 0.0, 1.0, 5.0]);
        f.extend_from_slice(&[0, 4, 5]);
        let (p2, f2) = repair(&p, &f, 4);
        assert_eq!(f2.len() / 3, 4);
        assert_eq!(p2.len() / 3, 4);
    }

    #[test]
    fn several_holes_of_one_component_are_filled() {
        // Two open tetrahedra sharing vertex 0: each one has a missing base.
        let (mut p, f) = tetra(0.0);
        let mut faces = f[..9].to_vec();
        p.extend_from_slice(&[-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0]);
        faces.extend_from_slice(&[0, 5, 4, 0, 4, 6, 0, 6, 5]);
        let (_, f2) = repair(&p, &faces, 1);
        assert_eq!(f2.len() / 3, 8);
        assert_manifold(&f2);
    }
}
