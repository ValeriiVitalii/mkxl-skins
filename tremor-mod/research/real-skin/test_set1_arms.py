import warnings

import numpy as np
import pytest

import set1_arms as sa

warnings.filterwarnings('ignore', category=RuntimeWarning)    # ложные предупреждения matmul у numpy на Accelerate

# кости правой руки в позе привязки (пробник arms_probe.py)
ELBOW = np.array([-2.0, 53.3, 154.2])
WRIST = np.array([11.2, 77.9, 140.0])
KNUCKLES = np.array([[19.2, 86.5, 135.1], [16.6, 88.0, 134.2], [13.9, 88.6, 133.9], [10.8, 88.5, 133.9]])
MIRROR = np.array([1.0, -1.0, 1.0])


def basis(a0, a1):
    axis = a1 - a0
    length = np.linalg.norm(axis)
    axis = axis / length
    up = np.array([0, 0, 1.0]) - axis[2] * axis
    up /= np.linalg.norm(up)
    return axis, length, up, np.cross(axis, up)


def at(t, theta, r=4.0, a0=ELBOW, a1=WRIST):
    """Точка на руке: доля t вдоль оси, угол theta (град) от тыла, расстояние r от оси."""
    axis, length, up, front = basis(a0, a1)
    th = np.radians(np.atleast_1d(theta).astype('f8'))
    t = np.atleast_1d(t).astype('f8')
    return a0 + np.outer(t * length, axis) + np.reshape(r, (-1, 1)) * (np.outer(np.cos(th), up) + np.outer(np.sin(th), front))


def fore(p, tiers=None):
    return sa.field(p, ELBOW, WRIST, sa.FORE_TIERS if tiers is None else tiers, sa.FORE_CHEVRON)


def profile(h, s):
    return h * (sa.BASE_SHARE + (1 - sa.BASE_SHARE) * s ** 2)


# --- поле пластин ---------------------------------------------------------------------------------------------------

def test_tiers_as_in_sketch():
    from ideas_sketch import FORE_TIERS, HAND_TIERS
    assert sa.FORE_TIERS == FORE_TIERS and sa.HAND_TIERS == HAND_TIERS
    assert (sa.FORE_CHEVRON, sa.HAND_CHEVRON, sa.BASE_SHARE, sa.EDGE_FADE) == (0.10, 0.0, 0.12, 25.0)


def test_profile_on_back_of_forearm():
    # на тыле (θ = 0) середина каждой пластины видна целиком: высота h·(0.12 + 0.88·s²)
    for k, (t0, t1, half, h) in enumerate(sa.FORE_TIERS):
        f = fore(at(t0 + sa.FORE_CHEVRON + 0.5 * (t1 - t0), 0))
        assert f.tier[0] == k
        assert f.s[0] == pytest.approx(0.5)
        assert f.height[0] == pytest.approx(profile(h, 0.5))


def test_height_zero_outside_tiers():
    t0, t1 = sa.FORE_TIERS[0][0], sa.FORE_TIERS[-1][1]
    c = sa.FORE_CHEVRON
    assert fore(at(t0 + c - 0.005, 0)).height[0] == 0              # выше первой пластины (у локтя)
    assert fore(at(t1 + c + 0.005, 0)).height[0] == 0              # за последней кромкой
    assert fore(at(0.25, 150.5)).height[0] == 0                    # внутренняя сторона
    assert fore(at(0.25, -150.5)).height[0] == 0
    assert fore(at(-0.1, 0)).tier[0] == -1
    assert fore(at(0.25, 0)).height[0] > 0


def test_max_at_lower_edge():
    # внутри видимой части каждой пластины высота растёт к нижней кромке и там равна полной высоте
    t = np.linspace(0, 1.2, 2401)
    f = fore(at(t, 0))
    for k, (t0, t1, half, h) in enumerate(sa.FORE_TIERS):
        mine = f.tier == k
        assert mine.sum() > 50
        assert np.all(np.diff(f.height[mine]) >= -1e-9)
        assert f.height[mine].max() == pytest.approx(h, rel=0.01)
        assert t[mine].max() == pytest.approx(t1 + sa.FORE_CHEVRON, abs=0.001)


def test_next_plate_comes_from_under_the_edge():
    # нахлёст: следующая пластина начинается под предыдущей (её поле там есть, но ниже), а видна с кромки
    # предыдущей — там высота резко падает, и расстояние «из-под кромки» отсчитывается от неё
    _, length, _, _ = basis(ELBOW, WRIST)
    c = sa.FORE_CHEVRON
    for k in range(len(sa.FORE_TIERS) - 1):
        edge = sa.FORE_TIERS[k][1] + c
        t0n, t1n, _, hn = sa.FORE_TIERS[k + 1]
        before, after = fore(at(edge - 0.002, 0)), fore(at(edge + 0.002, 0))
        under = fore(at(edge - 0.002, 0), [sa.FORE_TIERS[k + 1]])
        assert before.tier[0] == k and after.tier[0] == k + 1
        assert 0 < under.height[0] < 0.5 * before.height[0]
        assert after.height[0] == pytest.approx(profile(hn, (edge + 0.002 - t0n - c) / (t1n - t0n)), rel=1e-6)
        assert before.height[0] - after.height[0] > 1.5
        assert after.gap[0] == pytest.approx(0.002 * length, abs=1e-6)


def test_first_plate_gap_from_its_start():
    _, length, _, _ = basis(ELBOW, WRIST)
    start = sa.FORE_TIERS[0][0] + sa.FORE_CHEVRON
    assert fore(at(start + 0.02, 0)).gap[0] == pytest.approx(0.02 * length, abs=1e-6)


def test_chevron_and_edge_fade():
    # пластина заострена к кисти: у края по углу начинается раньше, чем на тыле; по углу сходит на нет за 25°
    t0, t1, half, h = sa.FORE_TIERS[1]
    c = sa.FORE_CHEVRON
    a = 120 / half
    assert fore(at(t0 + c * (1 - a) + 0.01, 120), [sa.FORE_TIERS[1]]).height[0] > 0
    assert fore(at(t0 + c * (1 - a) - 0.01, 120), [sa.FORE_TIERS[1]]).height[0] == 0
    mid = t0 + 0.5 * (t1 - t0)
    full = fore(at(mid + c * (1 - (half - 25) / half), half - 25), [sa.FORE_TIERS[1]])
    soft = fore(at(mid + c * (1 - (half - 12.5) / half), half - 12.5), [sa.FORE_TIERS[1]])
    assert full.height[0] == pytest.approx(profile(h, 0.5))
    assert soft.height[0] == pytest.approx(profile(h, 0.5) / 2)
    assert soft.fade[0] == pytest.approx(0.5)


def test_direction_is_radial():
    p = at([0.3, 0.6, 0.9], [0, 60, -100])
    f = fore(p)
    axis, _, _, _ = basis(ELBOW, WRIST)
    assert np.allclose(np.linalg.norm(f.dir, axis=1), 1)
    assert np.allclose(f.dir @ axis, 0, atol=1e-9)
    rel = p - ELBOW
    radial = rel - np.outer(rel @ axis, axis)
    assert np.allclose(np.sum(f.dir * radial, axis=1), np.linalg.norm(radial, axis=1))


def test_left_arm_mirrors_right():
    rng = np.random.default_rng(1)
    p = at(rng.uniform(-0.1, 1.2, 500), rng.uniform(-180, 180, 500), rng.uniform(2, 6, 500))
    r = fore(p)
    left = sa.field(p * MIRROR, ELBOW * MIRROR, WRIST * MIRROR, sa.FORE_TIERS, sa.FORE_CHEVRON)
    assert (r.height > 0).sum() > 200
    for k in ('height', 's', 'gap', 'tier', 'fade'):
        assert np.allclose(getattr(left, k), getattr(r, k))
    assert np.allclose(left.dir, r.dir * MIRROR)


def arm(side=1):
    m = np.array([1.0, side, 1.0])
    return sa.arm_from_bones(side, ELBOW * m, WRIST * m, KNUCKLES * m)


def test_arm_frame_back_of_hand_up():
    a = arm()
    assert a.back[2] > 0.8 and np.linalg.norm(a.back) == pytest.approx(1)
    assert np.allclose(arm(-1).back, a.back * MIRROR)


def test_hand_plate_on_back_of_hand():
    a = arm()
    hx, hl, hup, _ = basis(a.wrist, a.knuckles.mean(0))
    p = a.wrist + 0.6 * hl * hx + 2.0 * hup
    f = sa.arm_field(p[None], a)
    t0, t1, half, h = sa.HAND_TIERS[0]
    assert f.tier[0] == len(sa.FORE_TIERS)
    assert f.height[0] == pytest.approx(profile(h, (0.6 - t0) / (t1 - t0)))
    # ладонь и пальцы — без пластин
    assert sa.arm_field((a.wrist + 0.6 * hl * hx - 2.0 * hup)[None], a).height[0] == 0
    assert sa.arm_field((a.wrist + 1.2 * hl * hx + 2.0 * hup)[None], a).height[0] == 0


def test_hand_plate_gap_from_forearm_edge():
    # на тыле кисти последняя пластина предплечья заходит за запястье; плита кисти видна с её кромки,
    # и тень под кромкой отсчитывается оттуда, а не от начала плиты кисти (оно под пластиной предплечья)
    a = arm()
    axis, length, up, _ = basis(a.elbow, a.wrist)
    hx, hl, hup, _ = basis(a.wrist, a.knuckles.mean(0))
    t = np.linspace(0, 0.6, 601)
    p = a.wrist + np.outer(t * hl, hx) + 2.0 * hup
    f = sa.arm_field(p, a)
    first = np.argmax(f.tier == len(sa.FORE_TIERS))
    assert f.tier[first - 1] == len(sa.FORE_TIERS) - 1 and f.s[first - 1] > 0.99      # кромка предплечья
    assert (p[first] - a.wrist) @ axis > 2.0                   # кромка далеко за запястьем, плита кисти под ней
    assert f.gap[first] < 0.05
    # дальше растёт примерно как пройденный путь (кромка с шевроном слегка косая к этой линии)
    assert np.all(np.diff(f.gap[first:first + 100]) > 0)
    assert f.gap[first + 100] == pytest.approx(f.gap[first] + 100 * 0.001 * hl, rel=0.1)


def test_arm_field_mirror():
    rng = np.random.default_rng(2)
    a, b = arm(1), arm(-1)
    p = at(rng.uniform(0, 1.5, 800), rng.uniform(-180, 180, 800), rng.uniform(1, 5, 800))
    r, l = sa.arm_field(p, a), sa.arm_field(p * MIRROR, b)
    for k in ('height', 's', 'gap', 'tier'):
        assert np.allclose(getattr(l, k), getattr(r, k))


def test_knuckle_bumps():
    a = arm()
    k = a.knuckles[1]
    top = k + a.back * sa.KNUCKLE_UP
    n = np.tile(a.back, (3, 1))
    b = sa.knuckle_bump(np.array([top, top + a.back * 1.5, k - a.back * 1.0]), np.array([a.back, a.back, -a.back]), a)
    assert b[0] == pytest.approx(sa.KNUCKLE_H, rel=0.15)        # соседние костяшки добавляют немного
    assert 0 < b[1] < b[0]
    assert b[2] == 0                                             # снизу (ладонь) бугров нет
    # дальше по пальцу бугор сходит на нет
    hx, hl, _, _ = basis(a.wrist, a.knuckles.mean(0))
    far = top + hx * (sa.FINGER_KEEP + sa.FINGER_FADE + 0.1)
    assert sa.knuckle_bump(far[None], n[:1], a)[0] == 0


# --- лепка на собранном «Наборе 1» (Друза + пояс) ------------------------------------------------------------------

@pytest.fixture(scope='module')
def pkg():
    from mkx_package import Package
    return Package.load(sa.BASE)


@pytest.fixture(scope='module')
def orig_P():
    from druza_testlib import load_original
    from slots import MeshEdit
    return MeshEdit.load(load_original()).P.astype('f8')


@pytest.fixture(scope='module')
def edit0(pkg):
    from slots import MeshEdit
    return MeshEdit.load(pkg)


@pytest.fixture(scope='module')
def built(pkg):
    from slots import MeshEdit
    edit = MeshEdit.load(pkg)
    return edit, sa.apply(edit)


@pytest.fixture(scope='module')
def edit(built):
    return built[0]


@pytest.fixture(scope='module')
def arms(built):
    return built[1]


def skin_verts(e):
    from druza_mesh import _rows
    return np.unique(e.tris[_rows(e, sa.SKIN)])


def moved_verts(e0, e):
    return np.where((e.P != e0.P).any(1))[0]


def normals(T):
    return (T[:, 4:7].astype('f8') - 127.5) / 127.5


def dominant(e):
    W = sa.bone_weights(e)
    return np.array(e.names)[W.argmax(1)], W


def test_arm_frames_from_bones(edit0):
    a = sa.arm_frames(edit0)
    assert np.allclose(a[1].elbow, ELBOW, atol=0.1) and np.allclose(a[1].wrist, WRIST, atol=0.1)
    assert np.allclose(a[1].knuckles, KNUCKLES, atol=0.1)
    assert np.allclose(a[-1].elbow, ELBOW * MIRROR, atol=0.1) and np.allclose(a[-1].knuckles, KNUCKLES * MIRROR, atol=0.1)


def test_only_forearm_and_hand_skin_moves(edit0, edit):
    v = moved_verts(edit0, edit)
    assert 400 <= len(v) <= 1500
    assert np.isin(v, skin_verts(edit0)).all()
    P0 = edit0.P[v].astype('f8')
    assert (np.abs(P0[:, 1]) > 49).all()                      # сгиб локтя спереди начинается у |y| ≈ 50
    names, W = dominant(edit0)
    assert not any(n.endswith('Arm') or 'Shoulder' in n or 'Thumb' in n for n in names[v])
    for side in (-1, 1):
        a = sa.arm_frames(edit0)[side]
        axis, length, _, _ = basis(a.elbow, a.wrist)
        s = v[np.sign(P0[:, 1]) == side]
        assert ((edit0.P[s] - a.elbow) @ axis > 0).all()          # ниже локтя


def test_druza_scales_untouched(edit0, edit, orig_P):
    # чешуя «Друзы» на руке выше локтя уже сдвинута относительно оригинала — её вершины не трогаются
    druza = np.where(np.abs(edit0.P - orig_P).max(1) > 1e-4)[0]
    assert len(druza) > 1000
    assert np.array_equal(edit.P[druza], edit0.P[druza])
    assert np.array_equal(edit.T[druza], edit0.T[druza])


def test_palm_fingers_and_inner_side_stay(edit0, edit):
    v = moved_verts(edit0, edit)
    names, _ = dominant(edit0)
    skin = skin_verts(edit0)
    N0 = normals(edit0.T)
    for side in (-1, 1):
        a = sa.arm_frames(edit0)[side]
        mine = skin[np.sign(edit0.P[skin, 1]) == side]
        hx, hl, _, _ = basis(a.wrist, a.knuckles.mean(0))
        x = (edit0.P[mine] - a.wrist) @ hx
        # ладонь: кисть от запястья до костяшек, нормаль смотрит от тыла
        palm = mine[(x > 1.0) & (x < hl) & (N0[mine] @ a.back < -0.3)]
        assert len(palm) > 30 and not np.isin(palm, v).any()
        # пальцы: дальше самой дальней костяшки на полный спад бугра; большой палец целиком
        reach = ((a.knuckles - a.wrist) @ hx).max() + sa.FINGER_KEEP + sa.FINGER_FADE
        fingers = mine[(x > reach) | (np.char.find(names[mine].astype(str), 'Thumb') >= 0)]
        assert len(fingers) > 500 and not np.isin(fingers, v).any()
        # внутренняя сторона предплечья
        axis, length, up, front = basis(a.elbow, a.wrist)
        rel = edit0.P[mine].astype('f8') - a.elbow
        t = rel @ axis / length
        rad = rel - np.outer(rel @ axis, axis)
        theta = np.degrees(np.arctan2(rad @ front, rad @ up))
        inner = mine[(t > 0.1) & (t < 0.9) & (np.abs(theta) >= 150)]
        assert len(inner) > 20 and not np.isin(inner, v).any()


def test_lift_not_above_plate_heights(edit0, edit, arms):
    v = moved_verts(edit0, edit)
    d = np.linalg.norm(edit.P[v].astype('f8') - edit0.P[v], axis=1)
    assert d.max() <= sa.HEIGHT_SCALE * max(h for *_, h in sa.FORE_TIERS) + 1e-3
    assert np.allclose(d, arms.lift[v], atol=1e-3)
    assert (arms.lift[v] >= sa.MIN_LIFT).all() and (arms.lift[np.setdiff1d(np.arange(len(d)), v)] == 0).all()


def test_shape_as_sketch(edit0, edit):
    # вне бугров костяшек сдвиг — как в эскизе: высота и направление поля ideas_sketch._field (умноженные на HEIGHT_SCALE)
    from ideas_sketch import _field, FORE_TIERS, HAND_TIERS
    v = moved_verts(edit0, edit)
    for side in (-1, 1):
        a = sa.arm_frames(edit0)[side]
        s = v[np.sign(edit0.P[v, 1]) == side]
        P0 = edit0.P[s].astype('f8')
        free = np.linalg.norm(P0[:, None] - (a.knuckles + a.back * sa.KNUCKLE_UP)[None], axis=-1).min(1) > 4 * sa.KNUCKLE_R
        d1, h1, _, _ = _field(P0, a.elbow, a.wrist, FORE_TIERS, 0.10)
        d2, h2, _, _ = _field(P0, a.wrist, a.knuckles.mean(0), HAND_TIERS, 0.0)
        want = np.where((h2 > h1)[:, None], d2 * h2[:, None], d1 * h1[:, None]) * sa.HEIGHT_SCALE
        got = edit.P[s].astype('f8') - P0
        assert free.sum() > 200
        assert np.abs(got[free] - want[free]).max() < 1e-3


def test_knuckles_raised(edit0, edit, arms):
    # над каждым суставом есть вершина, поднятая в тыл кисти больше, чем дала бы одна плита
    for side in (-1, 1):
        a = arms.arms[side]
        for k in a.knuckles:
            near = np.where(np.linalg.norm(edit0.P.astype('f8') - (k + a.back * 1.0), axis=1) < 1.5)[0]
            up = (edit.P[near].astype('f8') - edit0.P[near]) @ a.back
            assert up.max() > 0.6 * sa.HEIGHT_SCALE * sa.KNUCKLE_H


def test_left_mirrors_right(edit0, edit):
    v = moved_verts(edit0, edit)
    P0 = edit0.P[v].astype('f8')
    d = edit.P[v].astype('f8') - P0
    side = np.sign(P0[:, 1])
    key = lambda s: np.sort(np.round(np.c_[P0[side == s] * [1, s, 1], d[side == s] * [1, s, 1]], 2), axis=0)
    assert (side > 0).sum() == (side < 0).sum()
    assert np.allclose(key(1), key(-1), atol=0.02)


def test_rest_of_mesh_unchanged(edit0, edit):
    v = moved_verts(edit0, edit)
    keep = np.setdiff1d(np.arange(len(edit0.P)), v)
    assert np.array_equal(edit.T[keep], edit0.T[keep])
    for a, b in ((edit.SK, edit0.SK), (edit.UV, edit0.UV), (edit.PM, edit0.PM), (edit.tris, edit0.tris), (edit.adj, edit0.adj)):
        assert np.array_equal(a, b)


def test_coincident_vertices_stay_together(edit0, edit):
    _, g = np.unique(np.round(edit0.P, 3), axis=0, return_inverse=True)
    g = g.ravel()
    lo = np.full((g.max() + 1, 3), np.inf); hi = np.full((g.max() + 1, 3), -np.inf)
    np.minimum.at(lo, g, edit.P); np.maximum.at(hi, g, edit.P)
    assert (hi - lo).max() < 1e-3


def geo_normals(P, tris, P0):
    g = np.unique(np.round(P0, 3), axis=0, return_inverse=True)[1].ravel()
    face = -np.cross(P[tris[:, 1]] - P[tris[:, 0]], P[tris[:, 2]] - P[tris[:, 0]])
    acc = np.zeros((g.max() + 1, 3))
    for k in range(3):
        np.add.at(acc, g[tris[:, k]], face)
    return acc[g] / np.maximum(np.linalg.norm(acc[g], axis=1, keepdims=True), 1e-12)


def test_moved_normals_face_outward(edit0, edit):
    from druza_mesh import _rows
    v = moved_verts(edit0, edit)
    n = normals(edit.T[v])
    assert np.allclose(np.linalg.norm(n, axis=1), 1, atol=0.03)
    g = geo_normals(edit.P.astype('f8'), edit.tris[_rows(edit, sa.SKIN)].astype('i8'), edit0.P.astype('f8'))[v]
    assert (np.sum(n * g, axis=1) > 0.3).all()
    # и от оси руки наружу
    for side in (-1, 1):
        a = sa.arm_frames(edit0)[side]
        s = np.sign(edit0.P[v, 1]) == side
        axis, _, _, _ = basis(a.elbow, a.wrist)
        rel = edit0.P[v[s]].astype('f8') - a.elbow
        rad = rel - np.outer(rel @ axis, axis)
        assert (np.sum(n[s] * rad, axis=1) > 0).mean() > 0.95


def test_moved_normals_shared_at_seams(edit0, edit):
    v = moved_verts(edit0, edit)
    _, g = np.unique(np.round(edit0.P[v], 3), axis=0, return_inverse=True)
    for k in np.unique(g):
        same = v[g.ravel() == k]
        if np.ptp(edit0.T[same, 4:7].astype(int), axis=0).max() == 0:
            assert np.ptp(edit.T[same, 4:7].astype(int), axis=0).max() == 0


def test_moved_tangents_game_format(edit0, edit):
    from druza_mesh import _rows
    from slots import tangent_frames
    v = moved_verts(edit0, edit)
    ref = tangent_frames(edit.P, edit.UV[:, :2], edit.tris[_rows(edit, sa.SKIN)], normals(edit.T))
    assert np.abs(ref[v, :3].astype(int) - edit.T[v, :3].astype(int)).max() <= 2
    assert (ref[v, 7] == edit.T[v, 7]).mean() > 0.97
    assert (edit.T[v, 3] == edit0.T[v, 3]).all()
    t = (edit.T[v, :3].astype('f8') - 127.5) / 127.5
    assert np.abs(np.sum(t * normals(edit.T[v]), axis=1)).max() < 0.05


# --- краска ----------------------------------------------------------------------------------------------------------

@pytest.fixture(scope='module')
def src(pkg):
    from build_druza import top_level
    return [top_level(pkg, f'Tremor_A1_{n}') for n in ('Diff', 'Norm', 'Pmsk')]


@pytest.fixture(scope='module')
def out(edit, arms, src):
    return sa.paint(edit, arms, *src)


def arr(img):
    return np.asarray(img).astype(int)


def lum(px):
    return px[..., :3] @ np.array([0.30, 0.59, 0.11])


def test_paint_rows_are_arm_skin(edit0, arms, orig_P):
    from druza_mesh import _rows, raster
    for side in (-1, 1):
        r = arms.paint_rows[side]
        assert len(r) > 500 and np.isin(r, _rows(edit0, sa.SKIN)).all()
        v = np.unique(edit0.tris[r])
        assert (edit0.P[v, 1] * side > 0).all()
        assert not (np.abs(edit0.P[v] - orig_P[v]).max(1) > 1e-4).any()       # без треугольников чешуи «Друзы»
    # обе руки смотрят в один участок атласа (левая со сдвигом v на 1)
    uv = edit0.UV[:, :2]
    left, right = raster(uv[edit0.tris[arms.paint_rows[-1]]], 2048), raster(uv[edit0.tris[arms.paint_rows[1]]], 2048)
    assert (left & right).sum() > 0.99 * right.sum()


def test_sizes_and_modes(out, src):
    for a, b in zip(out, src):
        assert a.size == b.size and a.mode == b.mode       # Diff 2048, Norm 4096, Pmsk 2048


def test_pmsk_unchanged(out, src):
    assert np.array_equal(arr(out[2]), arr(src[2]))


def test_only_allowed_pixels_change(out, src, edit0, arms):
    for a, b in zip(out[:2], src[:2]):
        changed = (arr(a) != arr(b)).any(-1)
        assert changed.sum() > 20000
        assert not (changed & ~sa.allowed_mask(edit0, arms, a.size[0])).any()


def test_painted_texels_not_shared(out, src, edit0, arms):
    # чужие треугольники (в том числе чешуя «Друзы» у локтя) с краской рук делят только кромку в одну точку
    from druza_mesh import ATLAS_SECTIONS, _rows, erode, raster
    mine = np.concatenate([arms.paint_rows[-1], arms.paint_rows[1]])
    others = np.setdiff1d(_rows(edit0, ATLAS_SECTIONS), mine)
    changed = (arr(out[0]) != arr(src[0])).any(-1)
    assert not (changed & erode(raster(edit0.UV[edit0.tris[others], :2], 2048), 1)).any()


def test_alpha_unchanged(out, src):
    # A у Diff — затенение, у Norm — своё; краска и её разгон в пустое место атласа трогают только RGB
    for a, b in zip(out[:2], src[:2]):
        assert np.array_equal(arr(a)[..., 3], arr(b)[..., 3])


def test_shadow_under_edges_and_light_lips(out, src, edit0, arms):
    m = sa.masks(edit0, arms, 2048)
    old, new = arr(src[0]), arr(out[0])
    assert m.shadow.sum() > 3000 and m.lip.sum() > 3000
    assert lum(new[m.shadow]).mean() < 0.35 * lum(old[m.shadow]).mean()        # до −80% у самой кромки
    ratio = lum(new[m.lip]).mean() / lum(old[m.lip]).mean()
    assert 1.12 < ratio < 1.25                                                  # +22%, кое-где упирается в 255
    plain = m.plate & ~m.shadow_any & ~m.lip_any
    assert plain.sum() > 20000 and np.array_equal(old[plain], new[plain])      # середина пластины — родная


def test_left_arm_wants_same_paint(edit0, arms):
    # краска считается по правой руке; по левой она вышла бы такой же. Развёртка хранится в half float, у левой
    # руки v на 1 больше и точность вдвое грубее (около точки атласа), поэтому линии кромок у неё могут
    # сдвинуться на точку: сравнивается место на модели и доля точек, где краска заметно разная
    img, place = {}, {}
    for side in (-1, 1):
        ys, xs, k = sa.diff_factor(edit0, arms, 2048, side)
        img[side] = np.full((2048, 2048), np.nan)
        img[side][ys, xs] = k
        _, _, p3, _, _ = sa._pixel_field(edit0, arms, 2048, side)
        place[side] = np.full((2048, 2048, 3), np.nan)
        place[side][ys, xs] = p3 * [1, side, 1]
    both = ~np.isnan(img[-1]) & ~np.isnan(img[1])
    assert np.percentile(np.linalg.norm(place[-1][both] - place[1][both], axis=1), 99.9) < 0.25     # см
    paint = both & ((img[1] != 1) | (img[-1] != 1))
    assert paint.sum() > 10000
    diff = np.abs(img[-1][paint] - img[1][paint])
    assert np.median(diff) < 0.01 and (diff > 0.05).mean() < 0.03


def nxy(px):
    return (px[..., :2] - 127.5) / 127.5


def test_norm_groove_under_edges(out, src, edit0, arms):
    # в карте нормалей меняется только канавка под кромкой: наклон к кромке (против роста расстояния от неё)
    S = 4096
    old, new = arr(src[1]), arr(out[1])
    g = sa.groove_pixels(edit0, arms, S)
    assert len(g.ys) > 20000
    d = nxy(new[g.ys, g.xs]) - nxy(old[g.ys, g.xs])
    deep = g.depth > 0.5
    assert np.linalg.norm(d[deep], axis=1).mean() > 0.25
    assert (np.sum(d[deep] * g.toward_gap[deep], axis=1) < 0).mean() > 0.9
    changed = (old != new).any(-1)
    groove = np.zeros((S, S), bool)
    groove[g.ys, g.xs] = True
    plate = sa.masks(edit0, arms, S).plate
    assert not (changed & plate & ~groove).any()                               # остальное на пластинах — родное


def test_rock_rect_share(out, src, edit0):
    # каменный прямоугольник предплечья — источник камня для других вещей: краска рук задевает его часть
    share = sa.rock_share(edit0, arr(src[0]), arr(out[0]))
    assert 0 < share < 0.5
