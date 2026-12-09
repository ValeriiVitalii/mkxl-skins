import os

import numpy as np
import pytest
from PIL import Image

import gear_bracers as gb
import gear_lib as gl
import gear_shins as gs
import gear_wraps as gw
import mkx_texture
from mkx_package import Package

DIFF, NORM, PMSK = gl.TEXTURES


@pytest.fixture(scope='module')
def tmp(tmp_path_factory):
    return tmp_path_factory.mktemp('shins')


@pytest.fixture(scope='module')
def built(tmp):
    return gs.build(str(tmp / 'main' / gl.CHAR), gl.ORIG)


@pytest.fixture(scope='module')
def alt(tmp):
    return gs.build(str(tmp / 'alt' / gl.CHAR), gl.ORIG, alt_trim=True)


@pytest.fixture(scope='module')
def orig():
    return gl.Edit.load(gl.ORIG, gl.BODY)


@pytest.fixture(scope='module')
def limb():
    return gs.limb()


@pytest.fixture(scope='module')
def edit(built):
    return gl.Edit.load(built, gl.BODY)


def _decoded(path, name, level=0):
    pkg = Package.load(path)
    t = mkx_texture.read_texture(pkg, name)
    return np.asarray(mkx_texture.decode_mip(pkg, t.mips[level]).convert('RGBA'), int)


def _blocks(mask):
    S = mask.shape[0]
    return mask.reshape(S // 4, 4, S // 4, 4).any((1, 3))


def _zone_texels(limb, S):
    t = gw.texels(limb, limb.edit, S)
    s, a = limb.coords(t, t.p3)
    sel = gs.inside(s, a)
    return t.take(sel), s[sel], a[sel]


def _parts(limb):
    t, s, a = _zone_texels(limb, 2048)
    aa = np.linalg.norm(t.px - t.p3, axis=1)
    rgb, ao, trim = gs.look(s, a, t.p3, aa, gw.hat_straw(gl.read_textures(gl.ORIG, [DIFF])[DIFF]))
    return t, s, a, rgb, ao, trim


# --- пакет и форма ---

def test_package_ok(built, alt):
    assert gl.assert_package_ok(built, gl.ORIG) == {gl.BODY, DIFF, NORM}
    assert gl.assert_package_ok(alt, gl.ORIG) == {gl.BODY, DIFF, NORM, PMSK}


def test_only_shin_zone_moves(orig, edit, limb):
    moved = np.where((edit.P != orig.P).any(1))[0]
    own = np.concatenate([s.verts for s in limb.sides.values()])
    assert 1000 <= len(moved) <= 1454 and np.isin(moved, own).all()
    s0, s1 = gs.zone(limb)
    for side in limb.sides.values():
        s, _, _ = side.cyl(orig.P[side.verts])
        m = np.isin(side.verts, moved)
        assert (s[m] > s0).all() and (s[m] < s1).all()
        # внутри зоны стоят на месте только точки, которые уже ближе MIN_MOVE к поверхности поножа
        rest = (s > s0 + gs.RAMP) & (s < s1 - gs.RAMP) & ~m
        _, r, th = side.cyl(orig.P[side.verts[rest]])
        target = limb.radius(s[rest], th) + gs.lift(s[rest], limb.arc(s[rest], th))
        assert rest.sum() <= 3 and (np.abs(r - target) < gw.MIN_MOVE).all()
    assert np.isin(np.where((edit.T != orig.T).any(1))[0], own).all()
    for key in ('SK', 'UV', 'PM', 'tris', 'adj'):
        assert np.array_equal(getattr(edit, key), getattr(orig, key)), key


def test_plates_stand_out(orig, edit, limb):
    # три пластины спереди выше подложки; сзади — гладкая подложка на BACK_LIFT над витками
    s0, s1 = gs.zone(limb)
    for side in limb.sides.values():
        s, r0, th = side.cyl(orig.P[side.verts])
        _, r1, _ = side.cyl(edit.P[side.verts])
        a = limb.arc(s, th)
        full = (s > s0 + gs.RAMP) & (s < s1 - gs.RAMP)
        over = r1 - limb.radius(s, th)
        plate = gs.plate_lift(s, a)
        back = full & (plate == 0)
        assert np.allclose(over[back], gs.BACK_LIFT, atol=gw.MIN_MOVE)
        top = full & (plate > 0.8 * plate.max())
        assert top.sum() > 40 and (over[top] > gs.BACK_LIFT + 0.3).all()
        assert 0.3 <= np.median((r1 - r0)[full]) <= 1.0
        centers = np.array([gs.plate_center(k, np.array([np.mean(gs.zone())]))[0] for k in (-1, 0, 1)])
        assert np.allclose(centers, [-centers[2], 0, centers[2]]) and centers[2] > 4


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
    assert ok.mean() > 0.99
    a, b = edit.P[L.verts][ok].astype('f8'), edit.P[R.verts][j[ok]].astype('f8')
    assert np.abs(a - b * [1, -1, 1]).max() < 0.02


def test_windings_smoothed(orig, edit, limb):
    s0, s1 = gs.zone(limb)
    lo, hi = s0 + gs.RAMP, s1 - gs.RAMP - gs.PLATE_TIP - gs.PLATE_END
    for side in limb.sides.values():
        P0, P1 = orig.P[side.verts].astype('f8'), edit.P[side.verts].astype('f8')
        before, after = gw.ring_spread(side, P0, lo, hi), gw.ring_spread(side, P1, lo, hi)
        assert before > 0.12 and after < 0.6 * before
        # без задуманных пластин — гладкая поверхность: витков в вершинах не осталось
        s, r, th = side.cyl(P1)
        flat = side.point(s, r - gs.plate_lift(s, limb.arc(s, th)), th)
        assert gw.ring_spread(side, flat, lo, hi) < 0.25 * before


def test_normals_outward(orig, edit, limb):
    moved = np.where((edit.P != orig.P).any(1))[0]
    N = (edit.T[:, 4:7].astype('f8') - 127.5) / 127.5
    for side in limb.sides.values():
        v = side.verts[np.isin(side.verts, moved)]
        s, _, th = side.cyl(edit.P[v])
        radial = side.point(s, np.ones(len(v)), th) - side.point(s, np.zeros(len(v)), th)
        assert ((N[v] * radial).sum(1) > 0.4).all()


# --- краска ---

def test_textures_change_only_under_paint(built, limb):
    for name in (DIFF, NORM):
        S = 4096 if name == NORM else 2048
        zone = gw.zone_mask(limb, gs, S)
        ok = _blocks(zone | gw.free_space(limb, S))
        a, b = _decoded(gl.ORIG, name), _decoded(built, name)
        changed = (a != b).any(-1)
        assert changed.sum() > 0.5 * zone.sum()
        assert not (_blocks(changed) & ~ok).any(), name
        foreign = gw.covered(S) & ~gw.island(limb, limb.edit, S)
        assert not (changed & foreign).any(), name


def test_does_not_touch_forearm_texels(built):
    fore = gb.limb()
    for name, S in ((DIFF, 2048), (NORM, 4096)):
        isl = gw.island(fore, fore.edit, S)
        a, b = _decoded(gl.ORIG, name), _decoded(built, name)
        assert not ((a != b).any(-1) & isl).any()


def test_colors(built, limb):
    t, s, a, rgb, ao, trim = _parts(limb)
    got = _decoded(built, DIFF)[t.ys, t.xs]
    assert np.abs(got[:, :3] - rgb).mean() < 4 and np.abs(got[:, 3] - ao).mean() < 4
    plate = gs.which_plate(s, a)
    body = (trim == 0)
    side_rgb = got[body & (np.abs(plate) == 1), :3].mean(0)
    mid_rgb = got[body & (plate == 0), :3].mean(0)
    assert np.abs(side_rgb - gs.NAVY).max() < 12 and side_rgb[2] > side_rgb[1] > side_rgb[0]
    assert (mid_rgb > side_rgb).all()
    straw = got[trim > 0.99, :3].mean(0)
    assert straw[0] > straw[1] > straw[2] and straw @ np.array(gw.LUMA) > 100
    assert 0.03 < (trim > 0.5).mean() < 0.2


def test_norm_flattened(built, limb):
    t, s, a = _zone_texels(limb, 4096)
    _, _, trim = gs.look(s, a, t.p3, np.linalg.norm(t.px - t.p3, axis=1), np.array([150.0, 130, 80]))
    flat = (trim == 0) & (gs.which_plate(s, a) == 0) & (np.abs(a) < 1.5)
    n0 = (_decoded(gl.ORIG, NORM)[t.ys, t.xs, :2] - 127.5) / 127.5
    n1 = (_decoded(built, NORM)[t.ys, t.xs, :2] - 127.5) / 127.5
    tilt0, tilt1 = np.linalg.norm(n0[flat], axis=1), np.linalg.norm(n1[flat], axis=1)
    assert np.median(tilt1) < 0.12 < np.median(tilt0)


def test_alt_trim_only_layer_under_trim(built, alt, limb):
    assert gl.changed_exports(built, alt) == {PMSK}
    t, s, a, rgb, ao, trim = _parts(limb)
    A, B = _decoded(built, PMSK), _decoded(alt, PMSK)
    diff = np.abs(A[..., :3] - B[..., :3]).max(-1)
    # R, G, B не меняются; перекодирование блоков BC7, где сменился A, даёт им шум
    assert diff.max() <= 16 and not (_blocks(diff > 0) & ~_blocks(A[..., 3] != B[..., 3])).any()
    assert np.median(B[t.ys[trim > 0.99], t.xs[trim > 0.99], 3]) >= 250
    near = np.zeros((2048, 2048), bool)
    near[t.ys[trim > 0], t.xs[trim > 0]] = True
    near = gw._dilate(gw._dilate(near)) | gw.free_space(limb, 2048)
    assert not ((A[..., 3] != B[..., 3]) & ~near).any()
    far = ~near[t.ys, t.xs]
    assert (B[t.ys[far], t.xs[far], 3] == 0).all()


def test_mask(limb, built):
    """Маска — то, что пишет сборка: зона в Diff 2048 и Norm 4096 вместе с разгоном в пустое место."""
    m = gs.mask()
    saved = np.asarray(Image.open(os.path.join(os.path.dirname(built), 'shins.png'))) > 0
    assert m.shape == (2048, 2048) and np.array_equal(m, saved)
    assert not (gw.zone_mask(limb, gs) & ~m).any()
    assert not (gl.pool_mask(gw.zone_mask(limb, gs, 4096), 2048) & ~m).any()
    for name in (DIFF, NORM):
        changed = (_decoded(gl.ORIG, name) != _decoded(built, name)).any(-1)
        k = changed.shape[0] // 2048
        own = np.kron(m, np.ones((k, k), bool))
        assert changed[own].mean() > 0.5, name
        # вне маски меняются только соседи в блоках BC7 с краской (перекодирование блока)
        assert not (changed & ~own & ~np.kron(_blocks(own), np.ones((4, 4), bool))).any(), name
    assert not (m & gb.mask()).any()
    assert not (m & gw.island(gb.limb(), gb.limb().edit, 2048)).any()


# --- проверки 1 и 2 ---

def _own(limb):
    return np.concatenate([s.verts for s in limb.sides.values()])


def _same_part(a, b, limb, item):
    ea, eb = gl.Edit.load(a, gl.BODY), gl.Edit.load(b, gl.BODY)
    own = _own(limb)
    assert np.array_equal(ea.P[own], eb.P[own]) and np.array_equal(ea.T[own], eb.T[own])
    for name, S in ((DIFF, 2048), (NORM, 4096)):
        z = gw.zone_mask(limb, item, S)
        assert np.array_equal(_decoded(a, name)[z], _decoded(b, name)[z]), name


@pytest.fixture(scope='module')
def both(tmp):
    """Наручи и поножи в обоих порядках, и наручи отдельно."""
    fore = gb.build(str(tmp / 'b' / gl.CHAR), gl.ORIG)
    bs = gs.build(str(tmp / 'bs' / gl.CHAR), fore)
    sb = gb.build(str(tmp / 'sb' / gl.CHAR), gs.build(str(tmp / 's' / gl.CHAR), gl.ORIG))
    return fore, bs, sb


def test_both_orders(both, built, limb):
    # проверка 1: каждая вещь та же поверх другой и в любом порядке
    fore, bs, sb = both
    gl.assert_package_ok(bs, fore)
    for path in (bs, sb):
        _same_part(path, built, limb, gs)
        _same_part(path, fore, gb.limb(), gb)
    ea, eb = gl.Edit.load(bs, gl.BODY), gl.Edit.load(sb, gl.BODY)
    assert all(np.array_equal(getattr(ea, k), getattr(eb, k)) for k in ('P', 'T', 'SK', 'UV', 'PM', 'tris', 'adj'))


def test_on_foreign_base(tmp, built, limb):
    pkg = Package.load(gl.ORIG)
    e = gl.Edit.load(pkg, gl.BODY)
    v = gl.section_verts(e, 0)
    v = v[(e.P[v, 2] > 40) & (e.P[v, 2] < 70)]          # штанины у колена, в том числе край над обмоткой
    e.P[v, 0] += 1.0
    e.write()
    out = {}
    for name, img in gl.read_textures(pkg).items():
        a = np.asarray(img).copy()
        S = a.shape[0]
        a[S // 10:S // 10 + S // 32, S // 2:S // 2 + S // 32] = (200, 30, 30, 255)
        out[name] = Image.fromarray(a)
    gl.write_textures(pkg, out)
    base = gl.save_package(pkg, str(tmp / 'foreign' / 'base.xxx'))
    path = gs.build(str(tmp / 'foreign' / gl.CHAR), base)
    gl.assert_package_ok(path, base)
    _same_part(path, built, limb, gs)
    assert np.array_equal(gl.Edit.load(base, gl.BODY).P[v], gl.Edit.load(path, gl.BODY).P[v])


def test_on_recolored_base(tmp, built, limb):
    base = gl.recolored_base(str(tmp / 'recolored' / 'base.xxx'))
    path = gs.build(str(tmp / 'recolored' / gl.CHAR), base)
    gl.assert_package_ok(path, base)
    e0, e1 = gl.Edit.load(built, gl.BODY), gl.Edit.load(path, gl.BODY)
    assert np.array_equal(e0.P, e1.P) and np.array_equal(e0.T, e1.T)
    z4 = gw.zone_mask(limb, gs, 4096)
    assert np.array_equal(_decoded(built, NORM)[z4], _decoded(path, NORM)[z4])
    t, s, a, rgb, ao, trim = _parts(limb)
    A, B = _decoded(built, DIFF)[t.ys, t.xs], _decoded(path, DIFF)[t.ys, t.xs]
    assert np.abs(A[trim == 0] - B[trim == 0]).mean() < 1
    assert np.abs(A[trim > 0.99, :3] - B[trim > 0.99, :3]).mean() > 10


def test_knot_outside_on_both_legs(limb):
    # проверка 4: краска одна на обе голени; узел с a > 0 должен оказаться снаружи на обеих
    s = np.array([gs._cords()[0]])
    for side in limb.sides.values():
        ths = np.linspace(-np.pi, np.pi, 3601)
        arcs = limb.arc(np.repeat(s, len(ths)), ths)
        p = [side.point(s, limb.radius(s, ths[[i]]), ths[[i]])[0] for i in
             (np.argmin(np.abs(arcs - gs.KNOT_A)), np.argmin(np.abs(arcs + gs.KNOT_A)))]
        assert abs(p[0][1]) > abs(p[1][1]) + 1


def test_rejects_other_structure(tmp, limb):
    pkg = Package.load(gl.ORIG)
    e = gl.Edit.load(pkg, gl.BODY)
    e.UV[limb.sides['Left'].verts[5], 0] += 0.01
    e.write()
    base = gl.save_package(pkg, str(tmp / 'other' / 'base.xxx'))
    with pytest.raises(ValueError):
        gs.build(str(tmp / 'other' / gl.CHAR), base)
