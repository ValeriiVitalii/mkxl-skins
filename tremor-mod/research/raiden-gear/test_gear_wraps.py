import numpy as np
import pytest

import gear_lib as gl
import gear_wraps as gw


@pytest.fixture(scope='module')
def orig():
    return gl.Edit.load(gl.ORIG, gl.BODY)


@pytest.fixture(scope='module')
def fore(orig):
    return gw.find_limb(orig, 'fore')


@pytest.fixture(scope='module')
def shin(orig):
    return gw.find_limb(orig, 'shin')


def _nearest(P, Q):
    """Номер ближайшей точки P для каждой точки Q и расстояние до неё."""
    d = np.linalg.norm(P[None, :, :] - Q[:, None, :], axis=2)
    i = d.argmin(1)
    return i, d[np.arange(len(Q)), i]


def test_find_limb_pieces(orig, fore, shin):
    for limb, n, bone in ((fore, 599, 'ForeArm'), (shin, 727, 'Leg')):
        assert set(limb.sides) == {'Left', 'Right'}
        for name, side in limb.sides.items():
            main = gl.main_bone(orig, side.verts)
            assert len(side.verts) == n and main.startswith(name) and bone in main
            assert np.isin(side.verts, gl.section_verts(orig, gw.SECTION)).all()
            assert np.isin(side.rows, gl.section_rows(orig, gw.SECTION)).all()
            assert np.array_equal(np.unique(orig.tris[side.rows]), side.verts)
        assert (orig.P[limb.sides['Left'].verts, 1] < 0).all() and (orig.P[limb.sides['Right'].verts, 1] > 0).all()


def test_find_limb_rejects_unknown(orig):
    with pytest.raises(ValueError):
        gw.find_limb(orig, 'neck')


def test_sides_share_atlas(orig, fore, shin):
    # проверка 4 плана: левая и правая сторона смотрят в одни точки атласа — краска кладётся один раз
    for limb, (u0, v0, u1, v1) in ((fore, (0.729, 0.772, 0.877, 0.990)), (shin, (0.546, 0.771, 0.721, 0.990))):
        m = {k: gl.texel_mask(orig.UV[:, :2], orig.tris[s.rows], 2048) for k, s in limb.sides.items()}
        assert (m['Left'] & m['Right']).sum() >= 0.999 * max(m['Left'].sum(), m['Right'].sum())
        for side in limb.sides.values():
            uv = orig.UV[side.verts, :2]
            assert np.allclose(uv.min(0), (u0, v0), atol=0.002) and np.allclose(uv.max(0), (u1, v1), atol=0.002)


def test_hems(fore, shin):
    # край рукава и начало кисти, край штанины и начало таби — по вершинам других секций у оси
    assert 9.0 < fore.hem[0] < 11.0 and 30.0 < fore.hem[1] < 32.0
    assert 19.0 < shin.hem[0] < 22.0 and 50.0 < shin.hem[1] < 52.0
    for limb in (fore, shin):
        assert limb.hem[0] < limb.span[0] < limb.span[1] < limb.hem[1]


def test_mirror_coordinates(orig, fore, shin):
    # у правой стороны угол отсчитывается зеркально: зеркальные точки получают те же (s, r, угол);
    # предплечья в модели зеркальны не до конца (десяток вершин расходится до 0,25 см) — они не в счёт
    for limb in (fore, shin):
        L, R = limb.sides['Left'], limb.sides['Right']
        PL = orig.P[L.verts].astype('f8')
        PR = orig.P[R.verts].astype('f8')
        idx, dist = _nearest(PR, PL * [1, -1, 1])
        ok = dist < 0.01
        assert ok.mean() > 0.97 and np.percentile(dist, 99) < 0.1
        a, b = L.cyl(PL[ok]), R.cyl(PR[idx[ok]])
        assert np.allclose(a[0], b[0], atol=0.02) and np.allclose(a[1], b[1], atol=0.02)
        assert np.abs(np.angle(np.exp(1j * (a[2] - b[2])))).max() < 0.005


def test_cyl_point_roundtrip(orig, fore):
    L = fore.sides['Left']
    P = orig.P[L.verts].astype('f8')
    s, r, th = L.cyl(P)
    assert np.allclose(L.point(s, r, th), P, atol=1e-4)


def test_fit_removes_windings(orig, fore, shin):
    for limb in (fore, shin):
        for side in limb.sides.values():
            P = orig.P[side.verts].astype('f8')
            s, r, th = side.cyl(P)
            z = (s > limb.span[0]) & (s < limb.span[1])
            res = r[z] - limb.radius(s[z], th[z])
            assert abs(np.median(res)) < 0.05 and res.std() < 0.4
            smooth = side.point(s, limb.radius(s, th), th)
            lo, hi = limb.span
            before, after = gw.ring_spread(side, P, lo, hi), gw.ring_spread(side, smooth, lo, hi)
            assert before > 0.12 and after < 0.01


def test_arc(fore, shin):
    for limb in (fore, shin):
        mid = np.mean(limb.span)
        th = np.array([-np.pi + 1e-4, -1.0, 0.0, 1.0, np.pi - 1e-4])
        a = limb.arc(np.full(len(th), mid), th)
        assert a[2] == pytest.approx(0.0, abs=1e-6) and (np.diff(a) > 0).all()
        per = limb.perimeter(np.array([mid]))[0]
        assert a[-1] - a[0] == pytest.approx(per, rel=0.01)
        r = limb.radius(np.full(360, mid), np.linspace(-np.pi, np.pi, 360, endpoint=False))
        assert 2 * np.pi * r.min() < per < 2 * np.pi * r.max() * 1.1


def test_texels_cover_islands(orig, fore, shin):
    for limb in (fore, shin):
        t = gw.texels(limb, orig, 1024)
        got = np.zeros((1024, 1024), bool)
        got[t.ys, t.xs] = True
        rows = np.concatenate([s.rows for s in limb.sides.values()])
        assert np.array_equal(got, gl.texel_mask(orig.UV[:, :2], orig.tris[rows], 1024))
        assert len(np.unique(t.ys * 1024 + t.xs)) == len(t.ys)
        s, a = limb.coords(t, t.p3)
        assert s.min() > limb.sides['Left'].cyl(orig.P[limb.sides['Left'].verts])[0].min() - 0.5


def test_texels_same_place_from_both_sides(orig, fore, shin):
    # проверка 4: одна точка атласа — одно место на конечности, с какой стороны его ни считай
    for limb in (fore, shin):
        tl, tr = gw.place(limb, orig, 'Left', 1024), gw.place(limb, orig, 'Right', 1024)
        kl, kr = tl.ys * 1024 + tl.xs, tr.ys * 1024 + tr.xs
        common, il, ir = np.intersect1d(kl, kr, return_indices=True)
        assert len(common) > 0.99 * len(kl)
        sl, al = limb.coords(tl, tl.p3)
        sr, ar = limb.coords(tr, tr.p3)
        ds, da = np.abs(sl[il] - sr[ir]), np.abs(al[il] - ar[ir])
        assert np.median(ds) < 0.02 and np.median(da) < 0.05
        assert np.percentile(ds, 99) < 0.2 and np.percentile(da, 99) < 0.3


def test_texel_steps(orig, fore):
    # соседняя точка атласа по x и y — шаг в доли сантиметра по поверхности
    t = gw.texels(fore, orig, 2048)
    step = np.linalg.norm(t.px - t.p3, axis=1)
    assert 0.03 < np.median(step) < 0.15


def test_free_space(orig, fore, shin):
    for limb in (fore, shin):
        free = gw.free_space(limb, 512)
        covered = gw.covered(512)
        assert not (free & covered).any() and free.any()
        foreign = covered & ~gw.island(limb, orig, 512)
        blocks = foreign.reshape(128, 4, 128, 4).any((1, 3))
        assert not (free.reshape(128, 4, 128, 4).any((1, 3)) & blocks).any()


def test_bleed_only_into_free_space():
    S = 16
    a = np.zeros((S, S, 4))
    painted = np.zeros((S, S), bool)
    painted[4:8, 4:8] = True
    a[painted] = (10, 20, 30, 40)
    free = np.zeros((S, S), bool)
    free[4:8, 8:11] = True
    free[0:3, 0:3] = True
    before = a.copy()
    gw.bleed(a, painted, free, 2)
    changed = (a != before).any(-1)
    assert changed[4:8, 8:10].all() and not changed[4:8, 10].any() and not changed[0:3, 0:3].any()
    assert np.allclose(a[4:8, 8:10], (10, 20, 30, 40))


def test_p2_tint():
    rgb = np.array([[100.0, 50.0, 20.0], [36.0, 44.0, 64.0]])
    out = gw.p2_tint(rgb)
    lum = rgb @ np.array(gw.LUMA)
    assert np.allclose(out, np.clip(lum[:, None] * np.array(gw.P2_TINT), 0, 255))


def test_rope_profile():
    across = np.linspace(-0.5, 0.5, 101)
    cov, tone, h = gw.rope(across, np.zeros_like(across), 0.6, 0.05)
    assert cov[50] == 1 and cov[0] == 0 and cov[-1] == 0
    assert abs(across[h.argmax()]) < 0.2 and h[0] == 0 and h[-1] == 0
    assert (tone > 0).all()


def test_welded_ends(orig, fore, shin):
    # край рукава и кисти (у голени — штанины и таби) сварены с обмоткой: эти вершины только на концах
    for limb in (fore, shin):
        for side in limb.sides.values():
            w = gw.welded(limb, side)
            s, _, _ = side.cyl(orig.P[side.verts[w]])
            assert 30 <= w.sum() <= 50
            assert ((s < limb.hem[0] + 0.5) | (s > limb.hem[1] - 0.5)).all()


def test_shell_refuses_welded(orig, fore):
    e = gl.Edit.load(gl.ORIG, gl.BODY)
    with pytest.raises(ValueError):
        gw.shell(e, fore, lambda s, a: np.full(len(s), 0.5), lambda s: np.ones(len(s)))
