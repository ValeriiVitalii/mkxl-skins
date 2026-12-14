import numpy as np
import pytest

import druza
from druza_mesh import apply
from druza_testlib import (body_after_relief, crop, load_original, outward_from_arm_axis, raster_foreign,
                           rect_pixels, section_rows, union)
from render import unpack_normals
from slots import MeshEdit, find_slot


@pytest.fixture(scope='module')
def edit0():
    return MeshEdit.load(load_original())


@pytest.fixture(scope='module')
def built():
    edit = MeshEdit.load(load_original())
    return edit, apply(edit)


@pytest.fixture(scope='module')
def edit(built):
    return built[0]


@pytest.fixture(scope='module')
def layout(built):
    return built[1]


def test_shape_matches_sketch(edit0, edit):       # edit0 — оригинал, edit — после apply
    body = body_after_relief(edit0)
    for side in (-1, 1):
        slab, cr = druza.build_side(body, side)
        want = np.concatenate([slab.arrays()[0], cr.arrays()[0]])
        got = edit.P[find_slot(edit0, side).verts[:len(want)]]
        assert np.allclose(np.sort(got, axis=0), np.sort(want, axis=0), atol=1e-3)


def test_budget(edit0):
    for side in (-1, 1):
        slab, cr = druza.build_side(body_after_relief(edit0), side)
        assert len(slab.pos) + len(cr.pos) <= 628 and len(slab.tri) + len(cr.tri) <= 1022


def test_part_uv_not_degenerate(edit0):
    # у каждой грани плиты и кристаллов своя развёртка ненулевой площади: иначе касательные не посчитать
    for part in druza.build_side(body_after_relief(edit0), 1):
        _, _, tri, uv = part.arrays()
        d1, d2 = uv[tri[:, 1]] - uv[tri[:, 0]], uv[tri[:, 2]] - uv[tri[:, 0]]
        assert (np.abs(d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]) > 1e-6).all()
        assert (uv >= 0).all() and (uv <= 1).all()


def test_relief_only_moves_positions(edit0, edit, layout):
    v = np.where(layout.height > 0.05)[0]
    assert len(v) > 1000                           # в эскизе сдвинуто 1338 вершин на обе руки
    assert np.array_equal(edit.SK[v], edit0.SK[v]) and np.array_equal(edit.UV[v], edit0.UV[v])
    rows = np.concatenate([section_rows(edit0, 2), section_rows(edit0, 3)])
    assert np.array_equal(edit.tris[rows], edit0.tris[rows])
    assert np.abs(edit.P[v] - edit0.P[v]).max() > 2


def test_relief_keeps_seams_closed(edit0, edit, layout):
    # вершины одной точки (шов развёртки) стояли в одном месте и должны остаться в одном месте
    moved = np.where(layout.height > 0.05)[0]
    for pid in np.unique(edit.PM[moved]):
        same = np.where(edit0.PM == pid)[0]
        if np.ptp(edit0.P[same], axis=0).max() < 1e-4:
            assert np.ptp(edit.P[same], axis=0).max() < 1e-4


def test_relief_keeps_welds_closed(edit0, edit):
    # вершины, стоявшие в одном месте (в том числе кожа и ремень с разными номерами точек), остаются вместе
    slots = np.concatenate([find_slot(edit0, -1).verts, find_slot(edit0, 1).verts])
    keep = np.setdiff1d(np.arange(len(edit0.P)), slots)
    _, group = np.unique(np.round(edit0.P[keep], 3), axis=0, return_inverse=True)
    group = group.ravel()
    lo = np.full((group.max() + 1, 3), np.inf); hi = np.full((group.max() + 1, 3), -np.inf)
    np.minimum.at(lo, group, edit.P[keep]); np.maximum.at(hi, group, edit.P[keep])
    assert (hi - lo).max() < 1e-3


def test_adjacency_matches_positions(edit0, edit):
    # каждая запись буфера соседства стоит там же, где одна из вершин своего треугольника (так в оригинале)
    for e in (edit0, edit):
        P, tri, adj = e.P.astype('f8'), e.tris.astype(int), e.adj.astype(int)
        d = np.linalg.norm(P[adj[:, 3:, None]] - P[tri[:, None, :]], axis=-1).min(-1)
        assert d.max() < 1e-3


def _directed_edges(part):
    pos, _, tri, _ = part.arrays()
    key = [tuple(p) for p in np.round(pos, 4).tolist()]
    return [key[i] + key[j] for a, b in ((0, 1), (1, 2), (2, 0)) for i, j in zip(tri[:, a], tri[:, b])]


def test_faces_consistently_oriented(edit0):
    # у согласованно обращённой поверхности каждое ребро проходится в одну сторону не больше одного раза
    for side in (-1, 1):
        for part in druza.build_side(body_after_relief(edit0), side):
            edges = _directed_edges(part)
            assert len(edges) == len(set(edges))


def test_relief_normals(edit, layout):
    v = np.where(layout.height > 0.05)[0]
    n = (edit.T[v, 4:7].astype('f4') - 127.5) / 127.5
    assert np.allclose(np.linalg.norm(n, axis=1), 1, atol=0.03)
    assert (np.sum(n * outward_from_arm_axis(edit.P[v]), axis=1) > 0).mean() > 0.95
    for pid in np.unique(edit.PM[v])[:200]:        # шов развёртки: одна точка — одна нормаль
        same = np.where(edit.PM == pid)[0]
        assert np.ptp(edit.T[same, 4:7].astype(int), axis=0).max() <= 1


def test_uv_layout(edit0, edit, layout):           # «на что смотреть» №2
    L, R = find_slot(edit0, -1), find_slot(edit0, 1)
    used = lambda s: s.verts[:544]
    # у зеркальной стороны грани обходятся в обратном порядке, поэтому сравниваются наборы точек развёртки
    left = np.unique(np.round(edit.UV[used(L), :2] - [0, 1], 3), axis=0)
    right = np.unique(np.round(edit.UV[used(R), :2], 3), axis=0)
    assert left.shape == right.shape and np.allclose(left, right, atol=2e-3)
    u0, v0, u1, v1 = union(layout.slab_rect, layout.crystal_rect)
    uv = edit.UV[used(R), :2]
    assert (uv[:, 0] >= u0).all() and (uv[:, 0] <= u1).all() and (uv[:, 1] >= v0).all() and (uv[:, 1] <= v1).all()


def test_free_rects_avoid_foreign(edit0, layout):
    foreign = raster_foreign(edit0, 2048)          # всё, кроме треугольников слотов
    for r in (layout.slab_rect, layout.crystal_rect):
        assert not crop(foreign, r, 2048).any()
        assert rect_pixels(r, 2048)[0] >= 60 and rect_pixels(r, 2048)[1] >= 24
