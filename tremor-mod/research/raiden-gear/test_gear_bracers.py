import os

import numpy as np
import pytest
from PIL import Image

import gear_bracers as gb
import gear_lib as gl
import gear_wraps as gw
import mkx_texture
from mkx_package import Package

DIFF, NORM, PMSK = gl.TEXTURES


@pytest.fixture(scope='module')
def tmp(tmp_path_factory):
    return tmp_path_factory.mktemp('bracers')


@pytest.fixture(scope='module')
def built(tmp):
    return gb.build(str(tmp / 'main' / gl.CHAR), gl.ORIG)


@pytest.fixture(scope='module')
def alt(tmp):
    return gb.build(str(tmp / 'alt' / gl.CHAR), gl.ORIG, alt_trim=True)


@pytest.fixture(scope='module')
def orig():
    return gl.Edit.load(gl.ORIG, gl.BODY)


@pytest.fixture(scope='module')
def limb():
    return gb.limb()


@pytest.fixture(scope='module')
def edit(built):
    return gl.Edit.load(built, gl.BODY)


def _decoded(path, name, level=0):
    pkg = Package.load(path) if isinstance(path, str) else path
    t = mkx_texture.read_texture(pkg, name)
    return np.asarray(mkx_texture.decode_mip(pkg, t.mips[level]).convert('RGBA'), int)


def _blocks(mask):
    S = mask.shape[0]
    return mask.reshape(S // 4, 4, S // 4, 4).any((1, 3))


def _zone_texels(limb, S):
    t = gw.texels(limb, limb.edit, S)
    s, a = limb.coords(t, t.p3)
    sel = gb.inside(s, a)
    return t.take(sel), s[sel], a[sel]


def _parts(limb):
    """Свойства краски в точках зоны: (точки, rgb, ao, trim)."""
    t, s, a = _zone_texels(limb, 2048)
    aa = np.linalg.norm(t.px - t.p3, axis=1)
    rgb, ao, trim = gb.look(s, a, t.p3, aa, gw.hat_straw(gl.read_textures(gl.ORIG, [DIFF])[DIFF]))
    return t, rgb, ao, trim


# --- пакет ---

def test_package_ok(built, alt):
    assert gl.assert_package_ok(built, gl.ORIG) == {gl.BODY, DIFF, NORM}
    assert gl.assert_package_ok(alt, gl.ORIG) == {gl.BODY, DIFF, NORM, PMSK}


# --- форма ---

def test_only_forearm_zone_moves(orig, edit, limb):
    moved = np.where((edit.P != orig.P).any(1))[0]
    own = np.concatenate([s.verts for s in limb.sides.values()])
    assert 900 <= len(moved) <= 1200 and np.isin(moved, own).all()
    s0, s1 = gb.zone(limb)
    for side in limb.sides.values():
        s, _, _ = side.cyl(orig.P[side.verts])
        m = np.isin(side.verts, moved)
        assert (s[m] > s0).all() and (s[m] < s1).all()
        assert m[(s > s0 + gb.RAMP) & (s < s1 - gb.RAMP)].all()
    framed = np.where((edit.T != orig.T).any(1))[0]
    assert np.isin(framed, own).all()
    for key in ('SK', 'UV', 'PM', 'tris', 'adj'):
        assert np.array_equal(getattr(edit, key), getattr(orig, key)), key
    hat0, hat1 = gl.Edit.load(gl.ORIG, gl.HAT), gl.Edit.load(edit.pkg, gl.HAT)
    assert all(np.array_equal(getattr(hat0, k), getattr(hat1, k)) for k in ('P', 'T', 'UV', 'tris'))


def test_lift(orig, edit, limb):
    s0, s1 = gb.zone(limb)
    for side in limb.sides.values():
        s, r0, _ = side.cyl(orig.P[side.verts])
        _, r1, _ = side.cyl(edit.P[side.verts])
        full = (s > s0 + gb.RAMP) & (s < s1 - gb.RAMP)
        lift = r1[full] - r0[full]
        assert 0.4 <= np.median(lift) <= 0.8
        assert lift.min() > -0.2 and lift.max() < 1.6
        assert np.allclose(r1[full], limb.radius(s[full], side.cyl(orig.P[side.verts])[2][full]) + gb.LIFT, atol=1e-3)


def test_seams_move_together(orig, edit):
    g = np.unique(np.round(orig.P.astype('f8'), gl.POS_DECIMALS), axis=0, return_inverse=True)[1].ravel()
    h = np.unique(np.round(edit.P.astype('f8'), gl.POS_DECIMALS), axis=0, return_inverse=True)[1].ravel()
    pairs = np.unique(np.c_[g, h], axis=0)
    assert len(np.unique(pairs[:, 0])) == len(pairs)


def test_sides_mirror(orig, edit, limb):
    L, R = limb.sides['Left'], limb.sides['Right']
    PL, PR = orig.P[L.verts].astype('f8'), orig.P[R.verts].astype('f8')
    d = np.linalg.norm(PR[None] - (PL * [1, -1, 1])[:, None], axis=2)
    j = d.argmin(1)
    ok = d[np.arange(len(PL)), j] < 0.01
    a, b = edit.P[L.verts][ok].astype('f8'), edit.P[R.verts][j[ok]].astype('f8')
    assert np.abs(a - b * [1, -1, 1]).max() < 0.02


def test_windings_smoothed(orig, edit, limb):
    s0, s1 = gb.zone(limb)
    for side in limb.sides.values():
        before = gw.ring_spread(side, orig.P[side.verts].astype('f8'), s0 + gb.RAMP, s1 - gb.RAMP)
        after = gw.ring_spread(side, edit.P[side.verts].astype('f8'), s0 + gb.RAMP, s1 - gb.RAMP)
        assert before > 0.12 and after < 0.25 * before


def test_normals_outward(orig, edit, limb):
    moved = np.where((edit.P != orig.P).any(1))[0]
    N = (edit.T[:, 4:7].astype('f8') - 127.5) / 127.5
    for side in limb.sides.values():
        v = side.verts[np.isin(side.verts, moved)]
        s, _, th = side.cyl(edit.P[v])
        radial = side.point(s, np.ones(len(v)), th) - side.point(s, np.zeros(len(v)), th)
        assert ((N[v] * radial).sum(1) > 0.6).all()
    assert set(np.unique(edit.T[moved, 7])) <= {0, 255}


# --- краска ---

def test_textures_change_only_under_paint(built, limb):
    for name in (DIFF, NORM):
        S = 4096 if name == NORM else 2048
        zone = gw.zone_mask(limb, gb, S)
        ok = _blocks(zone | gw.free_space(limb, S))
        a, b = _decoded(gl.ORIG, name), _decoded(built, name)
        changed = (a != b).any(-1)
        assert changed.sum() > 0.5 * zone.sum()
        assert not (_blocks(changed) & ~ok).any(), name
        foreign = gw.covered(S) & ~gw.island(limb, limb.edit, S)
        assert not (changed & foreign).any(), name


def test_does_not_touch_shin_texels(built):
    # bracers и shins не трогают точки атласа друг друга
    shin = gw.find_limb(gb.limb().edit, 'shin')
    for name, S in ((DIFF, 2048), (NORM, 4096)):
        isl = gw.island(shin, shin.edit, S)
        a, b = _decoded(gl.ORIG, name), _decoded(built, name)
        assert not ((a != b).any(-1) & isl).any()


def test_colors(built, limb):
    t, rgb, ao, trim = _parts(limb)
    got = _decoded(built, DIFF)[t.ys, t.xs]
    assert np.abs(got[:, :3] - rgb).mean() < 4 and np.abs(got[:, 3] - ao).mean() < 4
    leather = trim == 0
    navy = got[leather, :3].mean(0)
    assert np.abs(navy - gb.LEATHER).max() < 12 and navy[2] > navy[1] > navy[0]
    straw = got[trim > 0.99, :3].mean(0)
    assert straw[0] > straw[1] > straw[2] and straw @ np.array(gw.LUMA) > 100
    assert 0.08 < (trim > 0.5).mean() < 0.35


def test_norm_flattened(built, limb):
    # витки ушли из карты нормалей: под гладкой кожей наклоны малы
    t, s, a = _zone_texels(limb, 4096)
    _, _, trim = gb.look(s, a, t.p3, np.linalg.norm(t.px - t.p3, axis=1), np.array([150.0, 130, 80]))
    leather = trim == 0
    n0 = (_decoded(gl.ORIG, NORM)[t.ys, t.xs, :2] - 127.5) / 127.5
    n1 = (_decoded(built, NORM)[t.ys, t.xs, :2] - 127.5) / 127.5
    tilt0, tilt1 = np.linalg.norm(n0[leather], axis=1), np.linalg.norm(n1[leather], axis=1)
    assert np.median(tilt1) < 0.08 < np.median(tilt0)


def test_alt_trim_only_layer_under_trim(built, alt, limb):
    assert gl.changed_exports(built, alt) == {PMSK}
    t, rgb, ao, trim = _parts(limb)
    a, b = _decoded(built, PMSK), _decoded(alt, PMSK)
    # R, G, B не меняются; перекодирование блоков BC7, где сменился A, даёт им шум в несколько единиц
    rgb = np.abs(a[..., :3] - b[..., :3]).max(-1)
    assert rgb.max() <= 16 and not (_blocks(rgb > 0) & ~_blocks(a[..., 3] != b[..., 3])).any()
    assert np.median(b[t.ys[trim > 0.99], t.xs[trim > 0.99], 3]) >= 250
    near = np.zeros((2048, 2048), bool)
    near[t.ys[trim > 0], t.xs[trim > 0]] = True
    near = gw._dilate(gw._dilate(near)) | gw.free_space(limb, 2048)
    assert not ((a[..., 3] != b[..., 3]) & ~near).any()
    assert (b[t.ys[~near[t.ys, t.xs]], t.xs[~near[t.ys, t.xs]], 3] == 0).all()


def test_sign_symmetric():
    # проверка 4: развёртка рук общая и зеркальная — знак на бляхе должен совпадать со своим отражением
    x, y = np.meshgrid(np.linspace(-1, 1, 201), np.linspace(-1, 1, 201))
    sd = gb.sign_sd(x.ravel(), y.ravel())
    assert np.allclose(sd, gb.sign_sd(-x.ravel(), y.ravel()))
    inside = (sd > 0).mean()
    assert 0.08 < inside < 0.4
    assert (np.hypot(x.ravel(), y.ravel())[sd > 0] < gb.BOSS_RING).all()


def test_mask(limb, built):
    """Маска — то, что пишет сборка: зона в Diff 2048 и Norm 4096 вместе с разгоном в пустое место."""
    m = gb.mask()
    saved = np.asarray(Image.open(os.path.join(os.path.dirname(built), 'bracers.png'))) > 0
    assert m.shape == (2048, 2048) and np.array_equal(m, saved)
    assert not (gw.zone_mask(limb, gb) & ~m).any()
    assert not (gl.pool_mask(gw.zone_mask(limb, gb, 4096), 2048) & ~m).any()
    for name in (DIFF, NORM):
        changed = (_decoded(gl.ORIG, name) != _decoded(built, name)).any(-1)
        k = changed.shape[0] // 2048
        own = np.kron(m, np.ones((k, k), bool))
        assert changed[own].mean() > 0.5, name
        # вне маски меняются только соседи в блоках BC7 с краской (перекодирование блока)
        assert not (changed & ~own & ~np.kron(_blocks(own), np.ones((4, 4), bool))).any(), name
    shin = gw.find_limb(limb.edit, 'shin')
    assert not (m & gw.island(shin, shin.edit, 2048)).any()


# --- основа с чужими вещами и с другой расцветкой ---

def _foreign_base(path):
    """Оригинал с «чужой вещью»: сдвинуты вершины рубахи на плечах и закрашен кусок рубахи во всех текстурах."""
    pkg = Package.load(gl.ORIG)
    e = gl.Edit.load(pkg, gl.BODY)
    v = gl.section_verts(e, 0)
    v = v[(np.abs(e.P[v, 1]) > 20) & (e.P[v, 2] > 150)]
    e.P[v, 2] += 1.0
    e.write()
    out = {}
    for name, img in gl.read_textures(pkg).items():
        a = np.asarray(img).copy()
        S = a.shape[0]
        a[S // 10:S // 10 + S // 32, S // 2:S // 2 + S // 32] = (200, 30, 30, 255)
        out[name] = Image.fromarray(a)
    gl.write_textures(pkg, out)
    return gl.save_package(pkg, path), v


@pytest.fixture(scope='module')
def foreign(tmp):
    base, v = _foreign_base(str(tmp / 'foreign' / 'base.xxx'))
    return base, v, gb.build(str(tmp / 'foreign' / gl.CHAR), base)


def _same_item(a, b, limb):
    ea, eb = gl.Edit.load(a, gl.BODY), gl.Edit.load(b, gl.BODY)
    own = np.concatenate([s.verts for s in limb.sides.values()])
    assert np.array_equal(ea.P[own], eb.P[own]) and np.array_equal(ea.T[own], eb.T[own])
    for name, S in ((DIFF, 2048), (NORM, 4096)):
        z = gw.zone_mask(limb, gb, S)
        assert np.array_equal(_decoded(a, name)[z], _decoded(b, name)[z]), name


def test_on_foreign_base(foreign, built, limb):
    # проверка 1: поверх чужой вещи — та же геометрия и краска, чужое не тронуто
    base, v, path = foreign
    gl.assert_package_ok(path, base)
    _same_item(path, built, limb)
    e0, e1 = gl.Edit.load(base, gl.BODY), gl.Edit.load(path, gl.BODY)
    assert np.array_equal(e0.P[v], e1.P[v])
    for name in (DIFF, NORM, PMSK):
        a, b = _decoded(base, name), _decoded(path, name)
        S = a.shape[0]
        sq = (slice(S // 10, S // 10 + S // 32), slice(S // 2, S // 2 + S // 32))
        assert np.array_equal(a[sq], b[sq])


def test_on_recolored_base(tmp, built, limb):
    # проверка 2: на перекрашенной основе — та же геометрия, та же маска, рельеф тот же; солома — со шляпы основы
    base = gl.recolored_base(str(tmp / 'recolored' / 'base.xxx'))
    path = gb.build(str(tmp / 'recolored' / gl.CHAR), base)
    gl.assert_package_ok(path, base)
    e0, e1 = gl.Edit.load(built, gl.BODY), gl.Edit.load(path, gl.BODY)
    assert np.array_equal(e0.P, e1.P) and np.array_equal(e0.T, e1.T)
    z4 = gw.zone_mask(limb, gb, 4096)
    assert np.array_equal(_decoded(built, NORM)[z4], _decoded(path, NORM)[z4])
    t, rgb, ao, trim = _parts(limb)
    a, b = _decoded(built, DIFF)[t.ys, t.xs], _decoded(path, DIFF)[t.ys, t.xs]
    assert np.abs(a[trim == 0] - b[trim == 0]).mean() < 1
    assert np.abs(a[trim > 0.99, :3] - b[trim > 0.99, :3]).mean() > 10


def test_rejects_other_structure(tmp, limb):
    pkg = Package.load(gl.ORIG)
    e = gl.Edit.load(pkg, gl.BODY)
    v = limb.sides['Left'].verts[0]
    e.UV[v, 0] += 0.01
    e.write()
    base = gl.save_package(pkg, str(tmp / 'other' / 'base.xxx'))
    with pytest.raises(ValueError):
        gb.build(str(tmp / 'other' / gl.CHAR), base)
