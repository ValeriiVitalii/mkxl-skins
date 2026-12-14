import numpy as np
import pytest

import gear_crest as gc
import gear_hat as gh
import gear_lib as gl
import gear_ofuda as go
import mkx_texture
from mkx_package import Package

KEYS = ('P', 'T', 'SK', 'UV', 'PM', 'tris', 'adj')


@pytest.fixture(scope='module')
def orig():
    return gl.Edit.load(Package.load(gl.ORIG), gl.HAT)


@pytest.fixture(scope='module')
def body():
    return gl.Edit.load(Package.load(gl.ORIG), gl.BODY)


def _nv(edit, rows):
    return len(np.unique(edit.tris[rows]))


def _snapshot(edit):
    return {k: getattr(edit, k).copy() for k in KEYS}


def test_frame_by_structure(orig):
    f = gh.frame(orig)
    assert _nv(orig, f.shell) == 1720
    assert [_nv(orig, r) for r in f.rings] == [200, 210, 216]          # снизу вверх
    assert f.top_ring is f.rings[-1] and len(f.top_ring) == 256
    assert sorted(_nv(orig, r) for r in f.bridges) == [88, 100]
    assert sum(len(r) for r in f.bridges) == 232
    z = [orig.P[np.unique(orig.tris[r]), 2].mean() for r in f.rings]
    assert z == sorted(z)
    every = np.concatenate([f.shell] + f.rings + f.bridges)
    assert len(every) == len(np.unique(every)) == len(orig.tris)


def test_stocks_are_disjoint_and_closed(orig):
    c, o = gh.stock_of(orig, 'crest'), gh.stock_of(orig, 'ofuda')
    assert (len(c.verts), len(c.tri_rows)) == (216, 256)
    assert (len(o.verts), len(o.tri_rows)) == (188, 232)
    assert not np.isin(c.verts, o.verts).any() and not np.isin(c.tri_rows, o.tri_rows).any()
    f = gh.frame(orig)
    # перемычки — вслед за порядком frame: сначала большая
    assert o.verts[:100].tolist() == np.unique(orig.tris[f.bridges[0]]).tolist()
    with pytest.raises(KeyError):
        gh.stock_of(orig, 'belt')


def test_frame_texels_not_shared(orig, body):
    # точки атласа забираемых кусков не делит ни остальная шляпа, ни секции тела с атласом Raiden_B_DIFF
    f = gh.frame(orig)
    taken = np.concatenate([f.top_ring] + f.bridges)
    mine = gl.texel_mask(orig.UV[:, :2], orig.tris[taken], gh.ATLAS)
    others = gh.covered_mask(orig, body, exclude_rows=taken)
    assert mine.sum() > 50000
    assert not (mine & others).any()
    assert others.sum() > 2_000_000


def test_islands(orig):
    f = gh.frame(orig)
    ring = gh.islands(orig, f.top_ring)
    bridges = gh.islands(orig, np.concatenate(f.bridges))
    assert len(ring) == 8 and len(bridges) == 4
    for isl in ring + bridges:
        assert min(isl.size) >= 10 and max(isl.size) >= 120
        # вторая развёртка острова — аффинная от первой: новые точки ложатся в тот же участок второй развёртки
        v = np.unique(orig.tris[isl.rows])
        assert np.abs(isl.uv1(orig.UV[v, :2]) - orig.UV[v, 2:]).max() < 2e-3
    areas = [i.texels for i in bridges]
    assert areas == sorted(areas, reverse=True)
    assert bridges[0].size[0] > 500 and bridges[0].size[1] > 25


def test_island_layout_round_trip(orig):
    isl = gh.islands(orig, gh.frame(orig).top_ring)[0]
    along, across = np.array([0.0, 0.25, 1.0]), np.array([0.0, 0.5, 1.0])
    uv = isl.to_uv(along, across, (0.0, 1.0))
    x, y = uv[:, 0] * gh.ATLAS, uv[:, 1] * gh.ATLAS
    u0, v0, u1, v1 = isl.inner
    assert (x >= u0 - 1e-6).all() and (x <= u1 + 1e-6).all() and (y >= v0 - 1e-6).all() and (y <= v1 + 1e-6).all()
    a, c = isl.local(x, y, (0.0, 1.0))
    assert np.allclose(a, along, atol=1e-6) and np.allclose(c, across, atol=1e-6)


def test_shell_rays(orig):
    sh = gh.Shell(orig)
    p, n = sh.outer_front(10.0)
    assert 15.0 < p[0] < 16.5 and abs(p[1]) < 1e-6 and n[2] > 0.7 and n[0] > 0.3
    z = sh.underside(np.radians(-130), 24.5)
    assert -1.0 < z < 0.0
    assert sh.underside(np.radians(-130), 24.5) < sh.top(np.radians(-130), 24.5)


def _tetra(center, size=3.0):
    c = np.asarray(center, 'f8')
    a = size / np.sqrt(8)
    corners = c + a * np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], 'f8')
    pos, nrm, tris = [], [], []
    for f in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
        p = corners[list(f)]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        if np.dot(n, p.mean(0) - c) < 0:
            p, n = p[[0, 2, 1]], -n
        b = len(pos)
        pos += list(p)
        nrm += [n / np.linalg.norm(n)] * 3
        tris.append((b, b + 1, b + 2))
    uv = np.tile([[0.3, 0.68], [0.31, 0.68], [0.3, 0.69]], (4, 1))
    return gh.Detail(np.array(pos), np.array(nrm), np.array(tris), uv, uv.copy())


def test_place_takes_whole_stock(orig):
    e = gl.Edit.load(Package.load(gl.ORIG), gl.HAT)
    st = gh.stock_of(orig, 'ofuda')
    rest = gh.place(e, orig, 'ofuda', _tetra((-15, -15, -5)))
    assert len(rest.placed_verts) == 12 and len(rest.placed_rows) == 4
    rows = st.tri_rows
    live = np.ptp(e.tris[rows], axis=1) > 0
    # от перемычек не осталось обрывков: живы только строки детали, прочие строки запаса вырождены
    assert sorted(rows[live].tolist()) == sorted(rest.placed_rows.tolist())
    used = np.unique(e.tris[np.ptp(e.tris, axis=1) > 0])
    assert not np.isin(np.setdiff1d(st.verts, rest.placed_verts), used).any()
    assert len(gl.stock_left(e, orig, st).verts) == 0
    # остальное — как в оригинале
    other_v = np.setdiff1d(np.arange(len(e.P)), st.verts)
    other_r = np.setdiff1d(np.arange(len(e.tris)), rows)
    for k in ('P', 'T', 'SK', 'UV', 'PM'):
        assert np.array_equal(getattr(e, k)[other_v], getattr(orig, k)[other_v]), k
    assert np.array_equal(e.tris[other_r], orig.tris[other_r]) and np.array_equal(e.adj[other_r], orig.adj[other_r])


def test_place_busy_or_too_big_raises(orig):
    e = gl.Edit.load(Package.load(gl.ORIG), gl.HAT)
    gh.place(e, orig, 'crest', _tetra((15, 0, 12)))
    snap = _snapshot(e)
    with pytest.raises(ValueError, match='занят'):
        gh.place(e, orig, 'crest', _tetra((15, 0, 12)))
    d = _tetra((-15, -15, -5))
    big = gh.Detail(*(np.concatenate([a] * 20) for a in (d.pos, d.nrm)),
                    np.concatenate([d.tris + 12 * i for i in range(20)]), np.concatenate([d.uv0] * 20),
                    np.concatenate([d.uv1] * 20))
    with pytest.raises(ValueError, match='не влезает'):
        gh.place(e, orig, 'ofuda', big)
    assert all(np.array_equal(getattr(e, k), v) for k, v in snap.items())


def test_min_distance():
    tri = np.array([[[0, 0, 0], [10, 0, 0], [0, 10, 0]]], 'f8')
    pts = np.array([[1, 1, 2], [-3, 0, 0], [20, 20, 0]], 'f8')
    d = gh.min_distance(pts, tri)
    # третья точка ближе всего к середине гипотенузы (5, 5)
    assert np.allclose(d, [2, 3, np.hypot(15, 15)], atol=1e-6)


# --- обе вещи вместе ---

@pytest.fixture(scope='module')
def both(tmp_path_factory):
    d = tmp_path_factory.mktemp('hat-both')
    c = gc.build(str(d / 'c' / gl.CHAR), gl.ORIG)
    o = go.build(str(d / 'o' / gl.CHAR), gl.ORIG)
    co = go.build(str(d / 'co' / gl.CHAR), c)
    oc = gc.build(str(d / 'oc' / gl.CHAR), o)
    return c, o, co, oc


def _read(path):
    with open(path, 'rb') as f:
        return f.read()


def test_both_orders_same_package(both):
    _, _, co, oc = both
    gl.assert_package_ok(co, gl.ORIG, allowed=(gl.HAT,) + gl.TEXTURES)
    a, b = Package.load(co), Package.load(oc)
    assert gl.changed_exports(a, b) <= {'Raiden_B_DIFF', 'Raiden_B_Norm'}
    for name in (gl.BODY, gl.HAT):
        x, y = gl.Edit.load(a, name), gl.Edit.load(b, name)
        assert all(np.array_equal(getattr(x, k), getattr(y, k)) for k in KEYS), name
    # уровни текстур байт в байт до 64 точек на сторону атласа 2048. На мелких уровнях краска гребня и
    # талисманов попадает в один блок BC7: второй по счёту перекодирует его из уже сжатой краски первого,
    # и блок выходит чуть другим. Это уровни, где весь атлас — 32 точки и меньше. Допуск — как ORDER_MIP_UNITS
    # в gear_tests: с углём на опалённых талисманах (задача 8) разница на уровне 16 — 33 единицы
    for name in ('Raiden_B_DIFF', 'Raiden_B_Norm', 'Raiden_B_Pmsk'):
        t = mkx_texture.read_texture(a, name)
        for k, mip in enumerate(t.mips):
            x = np.frombuffer(a.data, 'u1')[mip.offset:mip.offset + mip.size].reshape(-1, 16)
            y = np.frombuffer(b.data, 'u1')[mip.offset:mip.offset + mip.size].reshape(-1, 16)
            blocks = int((x != y).any(1).sum())
            if mip.width * gh.ATLAS // t.mips[0].width >= 64:
                assert blocks == 0, (name, k)
            else:
                assert blocks <= 2, (name, k)
                dx = np.asarray(mkx_texture.decode_mip(a, mip), int) - np.asarray(mkx_texture.decode_mip(b, mip), int)
                assert np.abs(dx).max() <= 40, (name, k)


def test_both_take_whole_frame_and_keep_the_rest(both, orig):
    _, _, co, _ = both
    e = gl.Edit.load(co, gl.HAT)
    f = gh.frame(orig)
    for key in ('crest', 'ofuda'):
        assert len(gl.stock_left(e, orig, gh.stock_of(orig, key)).verts) == 0
    keep = np.concatenate([f.shell] + f.rings[:2])
    kv = np.unique(orig.tris[keep])
    for k in ('P', 'T', 'SK', 'UV', 'PM'):
        assert np.array_equal(getattr(e, k)[kv], getattr(orig, k)[kv]), k
    assert np.array_equal(e.tris[keep], orig.tris[keep]) and np.array_equal(e.adj[keep], orig.adj[keep])


def test_each_item_same_on_top_of_the_other(both):
    # вещь поверх другой даёт ту же геометрию шляпы на своих вершинах и ту же краску
    c, o, co, oc = both
    for single, key, combo in ((c, 'crest', co), (o, 'ofuda', oc)):
        orig = gl.Edit.load(gl.ORIG, gl.HAT)
        st = gh.stock_of(orig, key)
        a, b = gl.Edit.load(single, gl.HAT), gl.Edit.load(combo, gl.HAT)
        for k in ('P', 'T', 'SK', 'UV', 'PM'):
            assert np.array_equal(getattr(a, k)[st.verts], getattr(b, k)[st.verts]), (key, k)
        assert np.array_equal(a.tris[st.tri_rows], b.tris[st.tri_rows])
