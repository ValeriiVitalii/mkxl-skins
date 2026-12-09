import numpy as np
import pytest

import set1_belt as sb
from build_druza import top_level
from build_set1_belt import ensure_base
from druza_mesh import ATLAS_SECTIONS, _rows, erode, raster
from ideas_sketch import _knee as sketch_knee
from mkx_package import Package
from slots import MeshEdit, tangent_frames

KNEE = np.array([5.6, 15.7, 63.1])


@pytest.fixture(scope='module')
def pkg():
    return Package.load(ensure_base())


@pytest.fixture(scope='module')
def edit0(pkg):
    return MeshEdit.load(pkg)


@pytest.fixture(scope='module')
def built(pkg):
    edit = MeshEdit.load(pkg)
    return edit, sb.apply(edit)


@pytest.fixture(scope='module')
def edit(built):
    return built[0]


@pytest.fixture(scope='module')
def belt(built):
    return built[1]


@pytest.fixture(scope='module')
def src(pkg):
    return [top_level(pkg, f'Tremor_A1_{n}') for n in ('Diff', 'Norm', 'Pmsk')]


@pytest.fixture(scope='module')
def out(edit, belt, src):
    return sb.paint(edit, belt, *src)


def arr(img):
    return np.asarray(img).astype(int)


def cloth_verts(e):
    return np.unique(e.tris[_rows(e, (sb.CLOTH,))])


def moved_verts(e0, e):
    return np.where((e.P != e0.P).any(1))[0]


def normals(T):
    return (T[:, 4:7].astype('f8') - 127.5) / 127.5


# --- форма -------------------------------------------------------------------------------------------------------

def test_plate_is_belt_plate(edit0):
    rows = sb.plate_rows(edit0)
    v = np.unique(edit0.tris[rows])
    assert (len(rows), len(v)) == (428, 246)
    assert np.allclose(edit0.P[v].mean(0), (16.5, 0, 104.5), atol=1.0)
    assert np.isin(rows, _rows(edit0, (0,))).all()


def test_knee_centers_are_helper_bones(edit0):
    k = sb.knee_centers(edit0)
    assert np.allclose(k[1], KNEE, atol=0.1)
    assert np.allclose(k[-1], KNEE * [1, -1, 1], atol=0.1)


def pad_point(dy, dz):
    return KNEE + np.array([4.0, dy * sb.PAD_W, sb.PAD_UP + dz * sb.PAD_H])


def test_pad_profile():
    lift = lambda dy, dz: sb.knee_lift(pad_point(dy, dz)[None], KNEE)[0]
    assert lift(0, 0) == pytest.approx(sb.PAD_RAISE + sb.RIDGE_RAISE)
    assert lift(0.5, 0.3) == pytest.approx(sb.PAD_RAISE, abs=0.01)       # плато сбоку от ребра
    assert lift(1.05, 0) == 0 and lift(0, 1.05) == 0 and lift(0, -1.05) == 0
    assert 0 < lift(0.65, 0.8)                                            # сверху щиток широкий
    assert lift(0.65, -0.8) == 0                                          # книзу сужается
    # углы полной высоты: щиток читается как плита со скруглёнными углами, а не как овал эскиза
    assert lift(0.6, 0.6) >= sb.PAD_RAISE - 0.01


def test_pin_fades_lift():
    p = np.array([pad_point(0.3, 0.2), pad_point(0.3, 0.2) + [0, 0, 1.5], pad_point(0.3, 0.2) + [0, 0, 3.5]])
    free = sb.knee_lift(p, KNEE)
    pinned = sb.knee_lift(p, KNEE, pinned=p[:1])
    assert pinned[0] == 0
    assert 0 < pinned[1] < free[1]
    assert pinned[2] == pytest.approx(free[2])


def test_only_front_cloth_at_knees_moves(edit0, edit):
    v = moved_verts(edit0, edit)
    assert 60 <= len(v) <= 400
    assert np.isin(v, cloth_verts(edit0)).all()
    P0 = edit0.P[v]
    assert (P0[:, 0] > sb.FRONT_X).all() and (P0[:, 2] > 50).all() and (P0[:, 2] < 80).all()
    assert (np.abs(P0[:, 1]) > 5).all() and (np.abs(P0[:, 1]) < 27).all()
    assert np.array_equal(edit.P[v, 1:], edit0.P[v, 1:]) and (edit.P[v, 0] > edit0.P[v, 0]).all()
    # левая нога — зеркало правой
    side = np.sign(P0[:, 1])
    key = lambda s: np.sort(np.round(np.c_[P0[side == s] * [1, s, 1], (edit.P[v] - edit0.P[v])[side == s, 0]], 2), axis=0)
    assert np.allclose(key(1), key(-1), atol=0.02)


def test_pad_size_as_in_sketch(edit0, edit):
    lift = edit.P[:, 0] - edit0.P[:, 0]
    knees = sb.knee_centers(edit0)
    cloth = cloth_verts(edit0)
    for side in (-1, 1):
        front = cloth[(edit0.P[cloth, 0] > sb.FRONT_X) & (edit0.P[cloth, 1] * side > 0)]
        rr = sketch_knee(edit0.P[front].astype('f8'), knees[side])[0]
        assert (lift[front[rr < 0.7]] >= sb.PAD_RAISE - 0.05).all()
        assert (lift[front[rr > 1.15]] == 0).all()


def test_rest_of_mesh_unchanged(edit0, edit):
    v = moved_verts(edit0, edit)
    keep = np.setdiff1d(np.arange(len(edit0.P)), v)
    assert np.array_equal(edit.T[keep], edit0.T[keep])
    for a, b in ((edit.SK, edit0.SK), (edit.UV, edit0.UV), (edit.PM, edit0.PM), (edit.tris, edit0.tris), (edit.adj, edit0.adj)):
        assert np.array_equal(a, b)


def test_coincident_vertices_stay_together(edit0, edit):
    # швы развёртки и жёсткие рёбра: вершины одной точки двигаются вместе
    _, g = np.unique(np.round(edit0.P, 3), axis=0, return_inverse=True)
    g = g.ravel()
    lo = np.full((g.max() + 1, 3), np.inf); hi = np.full((g.max() + 1, 3), -np.inf)
    np.minimum.at(lo, g, edit.P); np.maximum.at(hi, g, edit.P)
    assert (hi - lo).max() < 1e-3


def test_welded_cloth_not_moved(edit0, edit):
    cloth = cloth_verts(edit0)
    others = np.setdiff1d(np.unique(edit0.tris[_rows(edit0, [i for i in range(9) if i != sb.CLOTH])]), cloth)
    welded_pos = {tuple(p) for p in np.round(edit0.P[others], 3).tolist()}
    welded = np.array([v for v in cloth if tuple(np.round(edit0.P[v], 3).tolist()) in welded_pos])
    near = welded[(edit0.P[welded, 2] > 45) & (edit0.P[welded, 2] < 80)]
    assert len(near) > 0                       # у колена ткань сварена с сапогом
    assert np.array_equal(edit.P[welded], edit0.P[welded])


def geo_normals(P, tris, P0):
    # нормаль поверхности в точке — по всем граням вокруг неё: у шва развёртки грани одной вершины смотрят в одну сторону
    g = np.unique(np.round(P0, 3), axis=0, return_inverse=True)[1].ravel()
    face = -np.cross(P[tris[:, 1]] - P[tris[:, 0]], P[tris[:, 2]] - P[tris[:, 0]])
    acc = np.zeros((g.max() + 1, 3))
    for k in range(3):
        np.add.at(acc, g[tris[:, k]], face)
    return acc[g] / np.maximum(np.linalg.norm(acc[g], axis=1, keepdims=True), 1e-12)


def test_moved_normals_face_outward(edit0, edit):
    v = moved_verts(edit0, edit)
    n = normals(edit.T[v])
    assert np.allclose(np.linalg.norm(n, axis=1), 1, atol=0.03)
    g = geo_normals(edit.P.astype('f8'), edit.tris[_rows(edit, (sb.CLOTH,))].astype('i8'), edit0.P.astype('f8'))[v]
    assert (np.sum(n * g, axis=1) > 0.3).all()
    assert (n[:, 0] > 0).mean() > 0.9           # перед колена смотрит вперёд


def test_moved_normals_shared_at_seams(edit0, edit):
    v = moved_verts(edit0, edit)
    _, g = np.unique(np.round(edit0.P[v], 3), axis=0, return_inverse=True)
    for k in np.unique(g):
        same = v[g.ravel() == k]
        if np.ptp(edit0.T[same, 4:7].astype(int), axis=0).max() == 0:
            assert np.ptp(edit.T[same, 4:7].astype(int), axis=0).max() == 0


def test_slope_normals_tilt(edit0, edit):
    # на скосе щитка нормаль заметно повернулась, на плато почти нет (плато сдвинуто параллельно)
    v = moved_verts(edit0, edit)
    turn = np.degrees(np.arccos(np.clip(np.sum(normals(edit.T[v]) * normals(edit0.T[v]), axis=1), -1, 1)))
    assert turn.max() > 20


def test_moved_tangents_game_format(edit0, edit):
    v = moved_verts(edit0, edit)
    ref = tangent_frames(edit.P, edit.UV[:, :2], edit.tris[_rows(edit, (sb.CLOTH,))], normals(edit.T))
    assert np.abs(ref[v, :3].astype(int) - edit.T[v, :3].astype(int)).max() <= 2
    assert (ref[v, 7] == edit.T[v, 7]).mean() > 0.97
    assert (edit.T[v, 3] == edit0.T[v, 3]).all()
    t = (edit.T[v, :3].astype('f8') - 127.5) / 127.5
    assert np.abs(np.sum(t * normals(edit.T[v]), axis=1)).max() < 0.05


# --- атлас -------------------------------------------------------------------------------------------------------

def test_plate_texels_not_shared(edit0, belt):
    tris = edit0.tris
    others = np.setdiff1d(_rows(edit0, ATLAS_SECTIONS), belt.plate_rows)
    plate = raster(edit0.UV[tris[belt.plate_rows], :2], 2048)
    assert plate.sum() > 50000
    assert not (plate & erode(raster(edit0.UV[tris[others], :2], 2048), 1)).any()


def test_knee_texels_shared_only_by_two_knees(edit0, belt):
    # обе штанины смотрят в один участок атласа (левая со сдвигом v на 1); больше этот участок никто не берёт
    m = sb.masks(edit0, belt, 2048)
    tris = edit0.tris
    mine = np.concatenate([belt.knee_rows[-1], belt.knee_rows[1]])
    others = np.setdiff1d(_rows(edit0, ATLAS_SECTIONS), mine)
    assert not ((m.stone | m.ring) & erode(raster(edit0.UV[tris[others], :2], 2048), 1)).any()
    left, right = raster(edit0.UV[tris[belt.knee_rows[-1]], :2], 2048), raster(edit0.UV[tris[belt.knee_rows[1]], :2], 2048)
    assert (left & right).sum() > 0.99 * right.sum()


def test_left_knee_wants_same_paint(edit0, belt):
    # краска считается по правой ноге; по левой она вышла бы такой же
    for side in (-1, 1):
        ys, xs, rr = sb.knee_field(edit0, belt, 2048, side)
        img = np.full((2048, 2048), np.nan)
        img[ys, xs] = rr
        if side < 0:
            left = img
    right = img
    both = ~np.isnan(left) & ~np.isnan(right) & (np.minimum(left, right) < 1.3)
    assert both.sum() > 10000
    assert np.percentile(np.abs(left[both] - right[both]), 99) < 0.02


# --- текстуры ----------------------------------------------------------------------------------------------------

def test_sizes_and_modes(out, src):
    for a, b in zip(out, src):
        assert a.size == b.size and a.mode == b.mode       # Diff 2048, Norm 4096, Pmsk 2048


def test_only_allowed_pixels_change(out, src, edit0, belt):
    for a, b in zip(out, src):
        changed = (arr(a) != arr(b)).any(-1)
        assert changed.sum() > 20000
        assert not (changed & ~sb.allowed_mask(edit0, belt, a.size[0])).any()


def lum(px):
    return px[..., :3] @ np.array([0.30, 0.59, 0.11])


def test_plate_diff_is_stone_with_slots(out, src, edit0, belt):
    m = sb.masks(edit0, belt, 2048)
    old, new = arr(src[0])[m.plate], arr(out[0])[m.plate]
    rock = sb.rock_pixels(edit0, arr(src[0]))
    warm = lambda px: (px[:, 0] - px[:, 2]).mean()
    assert warm(new) > warm(old) + 8                       # металл холодный, камень тёплый
    assert abs(warm(new) - warm(rock)) < 15
    assert np.corrcoef(lum(old), lum(new))[0, 1] > 0.6      # прорези и тени старой краски на месте
    assert np.array_equal(old[:, 3], new[:, 3])             # A в Diff — затенение, у пластины своё


def test_pad_diff_is_stone_with_shadow(out, src, edit0, belt):
    m = sb.masks(edit0, belt, 2048)
    old, new = arr(src[0]), arr(out[0])
    rock = sb.rock_pixels(edit0, old)
    assert abs(lum(new[m.stone]).mean() - lum(rock).mean()) < 0.25 * lum(rock).mean()
    assert lum(new[m.ring]).mean() < 0.85 * lum(old[m.ring]).mean()


def seam_pairs(edit0, belt, size):
    """Пары точек камня щитка, которые на модели рядом (< 0.3 см), а в атласе далеко (через шов полос штанов) или близко."""
    ys, xs, p3, _ = sb._place(edit0, belt.knee_rows[1], size)
    rr = sb.pad_coords(p3, belt.knees[1])[0]
    keep = rr < 0.85
    ys, xs, p3 = ys[keep], xs[keep], p3[keep]
    pick = np.random.default_rng(0).choice(len(ys), 4000, replace=False)
    d3 = np.linalg.norm(p3[pick, None] - p3[None], axis=-1)
    d2 = np.hypot(ys[pick, None] - ys[None], xs[pick, None] - xs[None])
    a, b = np.nonzero((d3 < 0.3) & (d2 > 20))
    c, e = np.nonzero((d3 < 0.3) & (d2 > 1) & (d2 < 6))
    return (ys[pick[a]], xs[pick[a]], ys[b], xs[b]), (ys[pick[c]], xs[pick[c]], ys[e], xs[e])


def test_pad_stone_continuous_across_seams(out, edit0, belt):
    # щиток лежит на нескольких полосах развёртки; камень берётся по месту на модели, поэтому на шве не рвётся
    across, within = seam_pairs(edit0, belt, 2048)
    assert len(across[0]) > 200
    px = arr(out[0])[..., :3]
    jump = lambda q: np.abs(px[q[0], q[1]] - px[q[2], q[3]]).mean()
    assert jump(across) < 1.3 * jump(within) + 2


def nxy(px):
    return (px[..., :2] - 127.5) / 127.5


def test_plate_norm_keeps_slots_and_gets_rock(out, src, edit0, belt):
    m = sb.masks(edit0, belt, 4096)
    old, new = nxy(arr(src[1])[m.plate]), nxy(arr(out[1])[m.plate])
    edge = np.linalg.norm(old, axis=1) > 0.3              # кромки прорезей
    assert edge.sum() > 2000
    cos = np.sum(old[edge] * new[edge], axis=1) / np.maximum(np.linalg.norm(old[edge], axis=1) * np.linalg.norm(new[edge], axis=1), 1e-9)
    assert (cos > 0.7).mean() > 0.85
    assert np.abs(new - old)[~edge].mean() > 0.03          # на ровном месте появился рельеф камня


def test_pad_norm_is_rock(out, src, edit0, belt):
    m = sb.masks(edit0, belt, 4096)
    new = nxy(arr(out[1])[m.stone])
    rock = nxy(sb.rock_pixels(edit0, arr(src[1])))
    assert 0.5 < new.std(0).mean() / rock.std(0).mean() < 2.0
    assert not np.array_equal(arr(out[1])[m.stone], arr(src[1])[m.stone])


def test_pmsk_layers(out, src, edit0, belt):
    m = sb.masks(edit0, belt, 2048)
    old, new = arr(src[2]), arr(out[2])
    assert (new[m.plate, 3] == 255).all()                  # металл -> второй слой (неметалл, шероховатость 0.5)
    assert (new[m.stone, 3] == 0).all()                    # ткань -> первый слой (матовее, без подповерхностного)
    covered = raster(edit0.UV[edit0.tris[_rows(edit0, ATLAS_SECTIONS)], :2], 2048)
    assert np.array_equal(new[covered, :3], old[covered, :3])   # смысл R, G, B неизвестен — не трогаем
