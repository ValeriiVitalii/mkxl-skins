import numpy as np
import pytest

import set1_mask as sm
from build_druza import top_level
from build_set1_mask import BASE
from set1_belt import rock_pixels
from druza_mesh import ATLAS_SECTIONS, _rows, erode, raster
from ideas_lib import vnoise3
from mkx_package import Package
from render import unpack_bones
from slots import MeshEdit, tangent_frames

HEAD = np.array([-0.38, 0.0, 196.84])


@pytest.fixture(scope='module')
def pkg():
    return Package.load(BASE)


@pytest.fixture(scope='module')
def edit0(pkg):
    return MeshEdit.load(pkg)


@pytest.fixture(scope='module')
def built(pkg):
    edit = MeshEdit.load(pkg)
    return edit, sm.apply(edit)


@pytest.fixture(scope='module')
def edit(built):
    return built[0]


@pytest.fixture(scope='module')
def mask(built):
    return built[1]


@pytest.fixture(scope='module')
def src(pkg):
    return [top_level(pkg, f'Tremor_A1_{n}') for n in ('Diff', 'Norm', 'Pmsk')]


@pytest.fixture(scope='module')
def out(edit, mask, src):
    return sm.paint(edit, mask, *src)


def arr(img):
    return np.asarray(img).astype(int)


def moved_verts(e0, e):
    return np.where((e.P != e0.P).any(1))[0]


def normals(T):
    return (T[:, 4:7].astype('f8') - 127.5) / 127.5


def rays(P, c=HEAD):
    r = np.asarray(P, 'f8') - c
    return r / np.linalg.norm(r, axis=1, keepdims=True)


# --- что такое маска (пробник mask_probe.py) -----------------------------------------------------------------------

def test_mask_is_two_pieces_on_mask_bone(edit0):
    rows = sm.mask_rows(edit0)
    v = np.unique(edit0.tris[rows])
    assert (len(rows), len(v)) == (1100, 707)
    assert np.isin(rows, _rows(edit0, (0,))).all()
    # лицевая часть 958 треугольников / 617 вершин и изнанка 142 / 90 — все грани изнанки смотрят к лицу
    sizes = sorted(len(np.unique(edit0.tris[r])) for r in sm.pieces(edit0, rows))
    assert sizes == [90, 617]
    # маска жёсткая: все вершины целиком на кости Mask
    bmap = np.array(edit0.mesh.chunks[edit0.mesh.sections[0].chunk].bone_map)
    bi, bw = unpack_bones(edit0.streams['skin'])
    mask_bone = edit0.names.index('Mask')
    assert ((bmap[bi[v]] == mask_bone) | (bw[v] == 0)).all()


def test_head_center_is_head_bone_behind_mask(edit0):
    c = sm.head_center(edit0)
    assert np.allclose(c, HEAD, atol=0.05)
    P = edit0.P[np.unique(edit0.tris[sm.mask_rows(edit0)])]
    # центр за маской и в её габаритах по y, z: лучи от него проходят через маску наружу
    assert (P[:, 0] > c[0] + 4).all()
    assert P[:, 1].min() < c[1] < P[:, 1].max() and P[:, 2].min() < c[2] < P[:, 2].max()


def test_welded_only_to_dark_cloth_of_openings(edit0):
    # маска сварена только с тёмными заплатками ткани в прорезях (секция 1, тоже на кости Mask)
    v = np.unique(edit0.tris[sm.mask_rows(edit0)])
    w = sm.welded(edit0, v)
    assert len(w) == 78 and np.isin(w, v).all()
    cloth = np.unique(edit0.tris[_rows(edit0, (1,))])
    key = {tuple(p) for p in np.round(edit0.P[cloth], 3).tolist()}
    assert all(tuple(p) in key for p in np.round(edit0.P[w], 3).tolist())


def test_mask_texels_not_shared(edit0):
    rows = sm.mask_rows(edit0)
    others = np.setdiff1d(_rows(edit0, ATLAS_SECTIONS), rows)
    mine = raster(edit0.UV[edit0.tris[rows], :2], 2048)
    assert mine.sum() > 90000
    assert not (mine & erode(raster(edit0.UV[edit0.tris[others], :2], 2048), 1)).any()


def test_native_tangents_match_game_format(edit0):
    # формула касательных slots.tangent_frames на родной маске даёт тот же знак бинормали
    rows = sm.mask_rows(edit0)
    v = np.unique(edit0.tris[rows])
    ref = tangent_frames(edit0.P, edit0.UV[:, :2], edit0.tris[rows], normals(edit0.T))
    assert (ref[v, 7] == edit0.T[v, 7]).all()


# --- форма: числа и профиль ----------------------------------------------------------------------------------------

def test_roughness_is_sketch_formula():
    P = np.random.default_rng(1).uniform([0, -10, 185], [20, 10, 210], (500, 3))
    want = (vnoise3(P, 0.55, 21) - 0.5) * 0.9 + (vnoise3(P, 1.3, 22) - 0.5) * 0.35
    assert np.allclose(sm.roughness(P), want)


def test_chip_profile():
    c = np.array([[10.0, 0.0, 190.0]])
    P = c + np.array([[0, 0, 0], [0, 1.0, 0], [0, 0, 2.9], [0, 0, 3.1]])
    d = sm.chip_depth(P, c, [3.0], [0.7])
    assert d[0] == pytest.approx(0.7)
    assert d[1] == pytest.approx(0.7 * (1 - 1 / 3) ** 0.6)
    assert 0 < d[2] < 0.1 and d[3] == 0


def test_chip_centers_on_mask_surface(edit0):
    rows = sm.mask_rows(edit0)
    c = sm.chip_centers(edit0.P, edit0.tris[rows])
    assert c.shape == (2, 3)
    # левая скула (y < 0, верх маски) и подбородок справа (y > 0, низ маски), на лицевой поверхности
    assert c[0, 1] < -4.5 and c[0, 2] > 198 and c[1, 1] > 3 and c[1, 2] < 193
    assert (sm.surface_distance(c, edit0.P[edit0.tris[rows].astype('i8')]) < 0.3).all()
    # y, z — как в ideas_sketch.idea_mask, только скол скулы сдвинут с y = −6.5 на −5.0: в эскизе его центр
    # за краем маски (кромка на этой высоте при y ≈ −6.1)
    assert np.allclose(c[:, 1:], [[-5.0, 199.5], [4.5, 191.0]], atol=0.05)


def test_point_triangle_distance():
    tri = np.array([[[0, 0, 0], [4, 0, 0], [0, 4, 0]], [[0, 0, 0], [0, 0, 0], [0, 0, 0]]], 'f8')
    P = np.array([[1, 1, 2.0], [5, 0, 0], [-3, -4, 0], [2, 2, -1]])
    assert np.allclose(sm.surface_distance(P, tri[:1]), [2.0, 1.0, 5.0, 1.0])
    # вырожденный треугольник (схлопнутый слот) — точка
    assert np.allclose(sm.surface_distance(P[:1], tri[1:]), [np.sqrt(6.0)])


# --- лепка -----------------------------------------------------------------------------------------------------------

def test_only_mask_verts_move_along_rays(edit0, edit, mask):
    v = moved_verts(edit0, edit)
    mine = np.unique(edit0.tris[sm.mask_rows(edit0)])
    assert len(v) > 300 and np.isin(v, mine).all()
    assert np.array_equal(np.sort(v), np.sort(mask.moved))
    d = (edit.P[v] - edit0.P[v]).astype('f8')
    shift = np.linalg.norm(d, axis=1)
    assert shift.max() <= sm.MAX_MOVE and shift.max() > 0.3
    # вдоль луча от центра головы, а не по нормали
    cos = np.abs(np.sum(d / shift[:, None] * rays(edit0.P[v]), axis=1))
    assert (cos > 0.999).all()


def test_rest_of_mesh_unchanged(edit0, edit):
    v = moved_verts(edit0, edit)
    keep = np.setdiff1d(np.arange(len(edit0.P)), v)
    assert np.array_equal(edit.P[keep], edit0.P[keep])
    assert np.array_equal(edit.T[keep], edit0.T[keep])
    for a, b in ((edit.SK, edit0.SK), (edit.UV, edit0.UV), (edit.PM, edit0.PM), (edit.tris, edit0.tris), (edit.adj, edit0.adj)):
        assert np.array_equal(a, b)


def test_coincident_vertices_stay_together(edit0, edit):
    _, g = np.unique(np.round(edit0.P, 3), axis=0, return_inverse=True)
    g = g.ravel()
    lo = np.full((g.max() + 1, 3), np.inf)
    hi = np.full((g.max() + 1, 3), -np.inf)
    np.minimum.at(lo, g, edit.P)
    np.maximum.at(hi, g, edit.P)
    assert (hi - lo).max() < 1e-3


def test_welded_not_moved_and_fade(edit0, edit):
    v = np.unique(edit0.tris[sm.mask_rows(edit0)])
    w = sm.welded(edit0, v)
    assert np.array_equal(edit.P[w], edit0.P[w])
    shift = np.linalg.norm((edit.P[v] - edit0.P[v]).astype('f8'), axis=1)
    dist = np.linalg.norm(edit0.P[v][:, None].astype('f8') - edit0.P[w][None], axis=-1).min(1)
    near = dist < sm.PIN_FADE
    assert (shift[near] <= sm.MAX_MOVE * dist[near] / sm.PIN_FADE + 1e-4).all()


def test_rough_surface_as_sketch(edit0, mask):
    # вдали от сварки, сколов и кожи сдвиг — шероховатость эскиза (усреднённая по совпадающим вершинам)
    v = mask.verts
    P = edit0.P[v].astype('f8')
    w = sm.welded(edit0, v)
    far = np.linalg.norm(P[:, None] - edit0.P[w][None], axis=-1).min(1) > sm.PIN_FADE
    chips = sm.chip_depth(P, sm.chip_centers(edit0.P, edit0.tris[mask.rows]), sm.CHIP_R, sm.CHIP_DEPTH) == 0
    free = far & chips & (np.abs(mask.bump) < sm.GAP_KEEP * mask.gap - 1e-6)
    assert free.sum() > 200
    assert np.corrcoef(mask.bump[free], sm.roughness(P[free]))[0, 1] > 0.95
    assert np.percentile(np.abs(mask.bump[free]), 75) > 0.1          # шероховатость заметна


def test_chips_dented(edit0, edit, mask):
    v = mask.verts
    P0 = edit0.P[v].astype('f8')
    c = sm.chip_centers(edit0.P, edit0.tris[mask.rows])
    out = np.sum((edit.P[v] - edit0.P[v]) * rays(P0), axis=1)
    for k in range(2):
        core = np.linalg.norm(P0 - c[k], axis=1) < 0.5 * sm.CHIP_R[k]
        assert core.sum() >= 5
        assert (out[core] < 0).all() and out[core].mean() < -0.3


def test_gap_to_face_kept(edit0, edit, mask):
    # маска не уходит в лицо, глаза и капюшон: сдвиг не больше половины исходного зазора до чужой поверхности
    v = mask.verts
    tri = sm.neighbour_tris(edit0, sm.mask_rows(edit0))
    before = sm.surface_distance(edit0.P[v], tri)
    after = sm.surface_distance(edit.P[v], tri)
    shift = np.linalg.norm((edit.P[v] - edit0.P[v]).astype('f8'), axis=1)
    assert np.allclose(mask.gap, before, atol=1e-4)
    assert (shift <= sm.GAP_KEEP * before + 1e-4).all()
    assert (after >= (1 - sm.GAP_KEEP) * before - 1e-4).all()
    assert before.min() < 0.3            # у переносицы маска почти касается кожи — ограничение работает


def geo_normals(P, tris, key):
    g = np.unique(key, axis=0, return_inverse=True)[1].ravel()
    face = -np.cross(P[tris[:, 1]] - P[tris[:, 0]], P[tris[:, 2]] - P[tris[:, 0]])
    acc = np.zeros((g.max() + 1, 3))
    for k in range(3):
        np.add.at(acc, g[tris[:, k]], face)
    return acc[g] / np.maximum(np.linalg.norm(acc[g], axis=1, keepdims=True), 1e-12)


def test_moved_normals_keep_side(edit0, edit, mask):
    # лицевая сторона смотрит наружу, изнанка — к лицу, как было; нормаль согласна с гранями вокруг
    v = mask.moved
    n0, n1 = normals(edit0.T[v]), normals(edit.T[v])
    assert np.allclose(np.linalg.norm(n1, axis=1), 1, atol=0.03)
    r = rays(edit0.P[v])
    side0, side1 = np.sum(n0 * r, axis=1), np.sum(n1 * r, axis=1)
    clear = np.abs(side0) > 0.3
    assert (np.sign(side0[clear]) == np.sign(side1[clear])).all()
    assert (side1 < -0.3).sum() > 30                                 # изнанка тоже сдвигалась
    key = np.c_[np.round(edit0.P, 3), edit0.T[:, 4:7]]
    g = geo_normals(edit.P.astype('f8'), edit.tris[sm.mask_rows(edit0)].astype('i8'), key)[v]
    assert (np.sum(n1 * g, axis=1) > 0.3).mean() > 0.97


def test_moved_normals_shared_at_seams(edit0, edit, mask):
    v = mask.moved
    key = np.c_[np.round(edit0.P[v], 3), edit0.T[v, 4:7]]
    _, g = np.unique(key, axis=0, return_inverse=True)
    g = g.ravel()
    for k in np.unique(g):
        same = v[g == k]
        assert np.ptp(edit.T[same, 4:7].astype(int), axis=0).max() == 0


def test_moved_tangents_game_format(edit0, edit, mask):
    v = mask.moved
    rows = sm.mask_rows(edit0)
    ref = tangent_frames(edit.P, edit.UV[:, :2], edit.tris[rows], normals(edit.T))
    assert np.abs(ref[v, :3].astype(int) - edit.T[v, :3].astype(int)).max() <= 2
    assert (ref[v, 7] == edit.T[v, 7]).all()
    assert (edit.T[v, 7] == edit0.T[v, 7]).mean() > 0.97             # лёгкая лепка развёртку не выворачивает
    assert (edit.T[v, 3] == edit0.T[v, 3]).all()
    t = (edit.T[v, :3].astype('f8') - 127.5) / 127.5
    assert np.abs(np.sum(t * normals(edit.T[v]), axis=1)).max() < 0.05


# --- краска ------------------------------------------------------------------------------------------------------

def lum(px):
    return px[..., :3] @ np.array([0.30, 0.59, 0.11])


def warm(px):
    return (px[:, 0] - px[:, 2]).mean()


def test_texels_are_mask_triangles(edit0, mask):
    t = sm.texels(edit0, mask, 2048)
    assert not (t & ~raster(edit0.UV[edit0.tris[mask.rows], :2], 2048)).any()
    assert t.sum() > 90000
    assert sm.texels(edit0, mask, 4096).sum() > 3.5 * t.sum()          # Norm вдвое крупнее


def test_sizes_and_modes(out, src):
    for a, b in zip(out, src):
        assert a.size == b.size and a.mode == b.mode       # Diff 2048, Norm 4096, Pmsk 2048


def test_only_allowed_pixels_change(out, src, edit0, mask):
    for a, b in zip(out, src):
        changed = (arr(a) != arr(b)).any(-1)
        assert changed.sum() > 20000
        assert not (changed & ~sm.allowed_mask(edit0, mask, a.size[0])).any()


def test_mask_diff_is_stone(out, src, edit0, mask):
    t = sm.texels(edit0, mask, 2048)
    old, new = arr(src[0])[t], arr(out[0])[t]
    rock = rock_pixels(edit0, arr(src[0]))
    # металл холоднее камня; средний цвет — камня основы, а не металла
    assert warm(new) > warm(old) + 6 and abs(warm(new) - warm(rock)) < 10
    assert abs(lum(new).mean() - lum(rock).mean()) < 0.2 * lum(rock).mean()
    mean = new[:, :3].mean(0)
    assert np.linalg.norm(mean - rock[:, :3].mean(0)) < np.linalg.norm(mean - old[:, :3].mean(0))
    # тени и прорези старой краски на месте; A в Diff — затенение, у маски своё
    assert np.corrcoef(lum(old), lum(new))[0, 1] > 0.6
    assert np.array_equal(old[:, 3], new[:, 3])


def test_dark_slots_stay_dark(out, src, edit0, mask):
    t = sm.texels(edit0, mask, 2048)
    old, new = lum(arr(src[0])[t]), lum(arr(out[0])[t])
    dark = old < 45
    assert dark.sum() > 3000
    assert new[dark].mean() < 0.6 * np.median(new)


def nxy(px):
    return (px[..., :2] - 127.5) / 127.5


def test_mask_norm_keeps_slots_and_gets_rock(out, src, edit0, mask):
    t = sm.texels(edit0, mask, 4096)
    old, new = nxy(arr(src[1])[t]), nxy(arr(out[1])[t])
    edge = np.linalg.norm(old, axis=1) > 0.3              # кромки прорезей и отверстий
    assert edge.sum() > 2000
    cos = np.sum(old[edge] * new[edge], axis=1) / np.maximum(np.linalg.norm(old[edge], axis=1) * np.linalg.norm(new[edge], axis=1), 1e-9)
    assert (cos > 0.7).mean() > 0.85
    assert np.abs(new - old)[~edge].mean() > 0.03          # на ровном месте появился рельеф камня


def test_pmsk_layer(out, src, edit0, mask):
    t = sm.texels(edit0, mask, 2048)
    old, new = arr(src[2]), arr(out[2])
    assert (new[t, 3] == sm.MASK_LAYER).all()
    covered = raster(edit0.UV[edit0.tris[_rows(edit0, ATLAS_SECTIONS)], :2], 2048)
    assert np.array_equal(new[covered, :3], old[covered, :3])   # смысл R, G, B неизвестен — не трогаем
