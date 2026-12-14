import os

import numpy as np
import pytest
from PIL import Image

import gear_hat as gh
import gear_lib as gl
import gear_ofuda as go
import mkx_texture
from mkx_package import Package
from render import unpack_normals

ALLOWED = (gl.HAT,) + gl.TEXTURES


@pytest.fixture(scope='module')
def orig():
    return gl.Edit.load(Package.load(gl.ORIG), gl.HAT)


@pytest.fixture(scope='module')
def body():
    return gl.Edit.load(Package.load(gl.ORIG), gl.BODY)


@pytest.fixture(scope='module')
def built(tmp_path_factory):
    d = tmp_path_factory.mktemp('ofuda')
    return go.build(str(d / 'ofuda' / gl.CHAR), gl.ORIG)


@pytest.fixture(scope='module')
def hat(built):
    return gl.Edit.load(built, gl.HAT)


@pytest.fixture(scope='module')
def placed(orig):
    e = gl.Edit.load(Package.load(gl.ORIG), gl.HAT)
    return go.apply(e, orig)


@pytest.fixture(scope='module')
def mask(orig):
    return go.mask(orig)


def _decoded(pkg, name, level=0):
    t = mkx_texture.read_texture(pkg, name)
    return np.asarray(mkx_texture.decode_mip(pkg, t.mips[level]).convert('RGBA'), int)


def _pool(m, f):
    h, w = m.shape
    return m.reshape(h // f, f, w // f, f).any((1, 3))


def test_package_ok(built):
    assert os.path.getsize(built) == os.path.getsize(gl.ORIG)
    changed = gl.assert_package_ok(built, gl.ORIG, allowed=ALLOWED)
    assert gl.HAT in changed and 'Raiden_B_DIFF' in changed
    assert gl.BODY not in changed and 'Raiden_B_Pmsk' not in changed


def test_only_bridges_change(hat, orig):
    st = gh.stock_of(orig, 'ofuda')
    other_v = np.setdiff1d(np.arange(len(orig.P)), st.verts)
    other_r = np.setdiff1d(np.arange(len(orig.tris)), st.tri_rows)
    for k in ('P', 'T', 'SK', 'UV', 'PM'):
        assert np.array_equal(getattr(hat, k)[other_v], getattr(orig, k)[other_v]), k
    assert np.array_equal(hat.tris[other_r], orig.tris[other_r]) and np.array_equal(hat.adj[other_r], orig.adj[other_r])
    live = st.tri_rows[np.ptp(hat.tris[st.tri_rows], axis=1) > 0]
    assert len(live) == len(go.detail(orig).tris)
    assert len(gl.stock_left(hat, orig, st).verts) == 0
    assert len(gl.stock_left(hat, orig, gh.stock_of(orig, 'crest')).verts) == 216


def test_written_like_apply(hat, placed):
    v, r = placed.rest.placed_verts, placed.rest.placed_rows
    d = placed.detail
    assert np.allclose(hat.P[v], d.pos, atol=1e-4)
    assert np.array_equal(hat.tris[r], v[d.tris[:, [0, 2, 1]]])
    assert (hat.SK[v] == hat.SK[0]).all()


def test_shape(placed):
    d = placed.detail
    assert len(placed.strips) == 3
    lengths = []
    for i, s in enumerate(placed.strips):
        for layer in (s.front, s.back):
            p = d.pos[layer]
            top, bottom = p[s.rows == 0], p[s.rows == s.rows.max()]
            assert np.isclose(np.linalg.norm(top[0] - top[-1]), go.WIDTH, atol=1e-3)
            if i != go.SHORT:
                assert np.isclose(np.linalg.norm(bottom[0] - bottom[-1]), go.WIDTH, atol=1e-3)
            # длина по бумаге: от середины верхней кромки до самой дальней точки низа
            assert np.isclose(np.linalg.norm(bottom - top.mean(0), axis=1).max(), s.length, atol=0.1)
        lengths.append(s.length)
        # два слоя со встречными нормалями на расстоянии толщины
        nf, nb = d.nrm[s.front], d.nrm[s.back]
        assert (np.sum(nf * nb, axis=1) < -0.99).all()
        gap = np.sum((d.pos[s.front] - d.pos[s.back]) * nf, axis=1)
        assert np.allclose(gap, go.THICK, atol=1e-3)
        # лицевой слой смотрит наружу, от оси шляпы
        radial = d.pos[s.front][:, :2] / np.linalg.norm(d.pos[s.front][:, :2], axis=1, keepdims=True)
        assert (np.sum(nf[:, :2] * radial, axis=1) > 0.6).all()
    long = [x for i, x in enumerate(lengths) if i != go.SHORT]
    assert all(7.0 <= x <= 9.0 for x in long) and len(set(np.round(lengths, 2))) == 3


def test_short_strip_burnt_off(placed):
    """Средняя полоска сгорела: заметно короче остальных (5,5–6,5 см вместо 9) и с рваным концом — зубцы
    геометрией: концы нижнего ряда на разной длине, и низ не ровная линия."""
    s = placed.strips[go.SHORT]
    assert go.SHORT == 1 and 5.5 <= s.length <= 6.5
    assert s.length <= min(x.length for i, x in enumerate(placed.strips) if i != go.SHORT) - 0.7
    ec, es = s.edge
    assert len(ec) >= 4 and np.ptp(es) >= 0.5 and es.min() >= 5.5
    # зубцы: соседние концы то длиннее, то короче
    assert (np.diff(np.sign(np.diff(es))) != 0).sum() >= 2
    d = placed.detail
    for layer in (s.front, s.back):
        bottom = s.rows == s.rows.max()
        assert bottom.sum() == len(ec)
        tri = d.tris[np.isin(d.tris, layer).all(1)]
        assert np.isin(layer[bottom], tri).all()
    for x in placed.strips:
        assert np.array_equal(np.sort(x.s[x.rows == x.rows.max()]), np.sort(x.edge[1]))


def test_hang_back_right_under_brim(placed, orig):
    sh = gh.Shell(orig)
    d = placed.detail
    for s in placed.strips:
        c = d.pos[np.concatenate([s.front, s.back])].mean(0)
        # сзади и справа (правая сторона — плюс Y): первый игрок стоит к камере правым боком
        assert c[0] < -5 and c[1] > 5
        for layer in (s.front, s.back):
            for p, row in zip(d.pos[layer], s.rows):
                az, r = np.arctan2(p[1], p[0]), np.hypot(p[0], p[1])
                under, over = sh.underside(az, r), sh.top(az, r)
                if row == 0:                                # верхняя кромка утоплена в поля
                    assert under < p[2] < over
                else:
                    assert p[2] < under - 0.1


def test_clear_of_hood_and_shoulders(built):
    m = gl.Model(built)
    hat = gl.Edit.load(built, gl.HAT)
    orig = gl.Edit.load(gl.ORIG, gl.HAT)
    placed = go.apply(gl.Edit.load(Package.load(gl.ORIG), gl.HAT), orig)
    v = placed.rest.placed_verts
    assert np.allclose(hat.P[v], placed.detail.pos, atol=1e-4)
    rows = np.concatenate([gl.section_rows(gl.Edit.load(gl.ORIG, gl.BODY), i) for i in gh.ATLAS_SECTIONS])
    for pose in (None, gl.POSES['arms_up'], gl.POSES['arms_down']):
        P, _, HP, _ = m.posed(pose)
        pts = gh.surface_points(HP, placed.rest.placed_rows, hat.tris, 4)
        tri = P[m.tris[rows]]
        near = (tri.min(1) < pts.max(0) + 5).all(1) & (tri.max(1) > pts.min(0) - 5).all(1)
        if near.any():
            assert gh.min_distance(pts, tri[near]).min() > go.HOOD_GAP


def test_faces_outward(hat, placed):
    r = placed.rest.placed_rows
    P = hat.P.astype('f8')
    t = hat.tris[r].astype('i8')
    face = -np.cross(P[t[:, 1]] - P[t[:, 0]], P[t[:, 2]] - P[t[:, 0]])
    face /= np.linalg.norm(face, axis=1, keepdims=True)
    N = unpack_normals(hat.T)
    for k in range(3):
        assert (np.sum(face * N[t[:, k]], axis=1) > 0.5).all()


def test_marks_read_the_right_way(placed):
    # «поперёк» развёртки растёт вправо для зрителя игры (UE3 левосторонняя: право = n × Z) на обоих слоях
    d = placed.detail
    for s in placed.strips:
        for layer in (s.front, s.back):
            n = d.nrm[layer].mean(0)
            right = np.cross(n, [0, 0, 1.0])
            x = d.pos[layer] @ right
            assert np.corrcoef(x, placed.across[layer])[0, 1] > 0.99


def test_mask_saved_and_not_shared(built, mask, orig, body):
    saved = np.asarray(Image.open(os.path.join(os.path.dirname(built), 'ofuda.png'))) > 127
    assert np.array_equal(saved, mask)
    f = gh.frame(orig)
    assert not (mask & gh.covered_mask(orig, body, exclude_rows=np.concatenate(f.bridges))).any()
    d = go.detail(orig)
    under = gl.texel_mask(d.uv0, d.tris, gh.ATLAS)
    assert not (under & ~mask).any()


def test_texel_budget(placed):
    # на каждую полоску с каждой стороны — не меньше 2500 точек атласа, поперёк не меньше 11 точек на см
    d = placed.detail
    for s in placed.strips:
        for layer in (s.front, s.back):
            t = d.tris[np.isin(d.tris, layer).all(1)]
            n = gl.texel_mask(d.uv0, t, gh.ATLAS).sum()
            assert n >= 2500
            uv = d.uv0[layer] * gh.ATLAS
            assert min(np.ptp(uv, axis=0)) / go.WIDTH >= 11


def test_paper_with_red_marks(built, placed):
    pkg = Package.load(built)
    diff = _decoded(pkg, 'Raiden_B_DIFF')[..., :3]
    d = placed.detail
    for s in placed.strips:
        for layer in (s.front, s.back):
            t = d.tris[np.isin(d.tris, layer).all(1)]
            m = gl.texel_mask(d.uv0, t, gh.ATLAS)
            px = diff[m]
            red = (px[:, 0] > 110) & (px[:, 1] < 80) & (px[:, 2] < 80)
            assert 0.03 < red.mean() < 0.3
            paper = np.median(px[~red], 0)
            assert np.abs(paper - go.PAPER_RGB).max() <= 8
    norm = _decoded(pkg, 'Raiden_B_Norm')
    under = gl.texel_mask(d.uv0, d.tris, gh.ATLAS)
    assert np.abs(np.median(norm[np.kron(under, np.ones((2, 2), bool))][:, :3], 0) - gh.FLAT_NORMAL).max() <= 3


def _layer_texels(placed, i, k):
    """Точки атласа под треугольниками слоя k (0 — лицо) полоски i: ys, xs, s и c (см, как Strip.c)."""
    d, st = placed.detail, placed.strips[i]
    layer = (st.front, st.back)[k]
    m = gl.texel_mask(d.uv0, d.tris[np.isin(d.tris, layer).all(1)], gh.ATLAS)
    ys, xs = np.nonzero(m)
    isl = placed.islands[(go.ISLAND_FRONT, go.ISLAND_BACK)[k]]
    a, b = isl.local(xs + 0.5, ys + 0.5, st.span[k])
    return ys, xs, a * st.length, (np.clip(b, 0, 1) - 0.5) * go.WIDTH / st.cdir[k]


def test_charred_bottom(built, placed):
    """Низ каждой полоски обуглен с обеих сторон, выше — подпалина, верх — чистая бумага. Ширина угольной полосы
    у полосок разная, в пределах 0,6–1,5 см."""
    diff = _decoded(Package.load(built), 'Raiden_B_DIFF')[..., :3]
    assert len(set(go.CHAR_DEPTH)) == 3
    assert 0.6 <= min(go.CHAR_DEPTH) - go.CHAR_JAG and max(go.CHAR_DEPTH) + go.CHAR_JAG <= 1.5
    widths = []
    for i, st in enumerate(placed.strips):
        for k in (0, 1):
            ys, xs, s, c = _layer_texels(placed, i, k)
            dist = np.interp(c, *st.edge) - s
            px = diff[ys, xs]
            dark = px.max(1) < 70
            assert dark[dist < 0.5].mean() > 0.95, (i, k)
            top = s < 1.0
            assert np.abs(np.median(px[top], 0) - go.PAPER_RGB).max() <= 8, (i, k)
            # подпалина: между углём и бумагой точки темнее бумаги, но не уголь
            mid = (dist > go.CHAR_DEPTH[i] + go.CHAR_JAG + 0.1) & (dist < go.CHAR_DEPTH[i] + 0.6)
            sing = px[mid].astype(float)
            assert (sing.mean(1) < np.mean(go.PAPER_RGB) - 20).mean() > 0.5 and (sing.max(1) >= 70).mean() > 0.5, (i, k)
            # ширина угольной полосы — по точкам у середины ширины (подпалины на бумаге выше 3 см от края)
            mc = (np.abs(c) < 0.6) & (dist < 2.5)
            widths.append(np.percentile(dist[mc & dark], 99))
    assert all(0.5 <= w <= 1.7 for w in widths), widths
    assert np.ptp(widths) > 0.15


def test_scorch_spots(built, placed):
    """Подпалины на бумаге: в середине уголь с обеих сторон; знак под первой темнеет."""
    diff = _decoded(Package.load(built), 'Raiden_B_DIFF')[..., :3]
    assert 1 <= len(go.SPOTS) <= 2
    inked = 0
    for j, (i, s0, c0, rad) in enumerate(go.SPOTS):
        for k in (0, 1):
            ys, xs, s, c = _layer_texels(placed, i, k)
            core = np.hypot(s - s0, c - c0) < rad * go.SPOT_CORE * 0.5
            assert core.sum() > 5 and (diff[ys[core], xs[core]].max(1) < 70).all(), (j, k)
            if j == 0:
                st = placed.strips[i]
                isl = placed.islands[(go.ISLAND_FRONT, go.ISLAND_BACK)[k]]
                my, mx, cov = go._marks(isl, st.span[k], st.length)
                ink = np.zeros((gh.ATLAS, gh.ATLAS), bool)
                ink[my[cov > 0.9], mx[cov > 0.9]] = True
                under = ink[ys, xs] & (np.hypot(s - s0, c - c0) < rad * go.SPOT_CORE)
                inked += under.sum()
                assert not (diff[ys[under], xs[under]][:, 0] > 110).any()
    assert inked > 10


# sha256 пакета талисманов из оригинала до того, как форма и краска стали функциями с параметрами (задача 9)
SCORCHED_SHA256 = '8d854cdcc687de24a5f33b6e18c5c97f54df619927c2cb17b36ae02c1b190155'


def test_scorched_build_unchanged(built):
    """Опалённые талисманы основной шляпы собираются байт в байт как до обобщения кода под белые (gear_ofuda3)."""
    import hashlib
    with open(built, 'rb') as f:
        assert hashlib.sha256(f.read()).hexdigest() == SCORCHED_SHA256


def test_deterministic(built, tmp_path):
    again = go.build(str(tmp_path / 'again' / gl.CHAR), gl.ORIG)
    with open(built, 'rb') as a, open(again, 'rb') as b:
        assert a.read() == b.read()


def test_paper_is_shirt_white(body):
    # бумага — белая ткань рубахи из атласа основы (дизайн): грудь и живот спереди
    diff = np.asarray(gl.read_textures(Package.load(gl.ORIG), ['Raiden_B_DIFF'])['Raiden_B_DIFF'])[..., :3]
    rows = gl.section_rows(body, 0)
    c = body.P[body.tris[rows]].mean(1)
    sel = rows[(c[:, 0] > 10) & (c[:, 2] > 100) & (c[:, 2] < 150) & (np.abs(c[:, 1]) > 8)]
    m = gl.texel_mask(body.UV[:, :2], body.tris[sel], gh.ATLAS)
    assert np.abs(np.median(diff[m], 0) - go.PAPER_RGB).max() <= 6


def test_texture_blocks_change_only_under_paint(built, mask):
    a, b = Package.load(gl.ORIG), Package.load(built)
    for name in ('Raiden_B_DIFF', 'Raiden_B_Norm'):
        t = mkx_texture.read_texture(a, name)
        m = mask if t.mips[0].width == gh.ATLAS else np.kron(mask, np.ones((2, 2), bool))
        for k, mip in enumerate(t.mips):
            if mip.width < 4:
                break
            x = np.frombuffer(a.data, 'u1')[mip.offset:mip.offset + mip.size].reshape(-1, 16)
            y = np.frombuffer(b.data, 'u1')[mip.offset:mip.offset + mip.size].reshape(-1, 16)
            changed = (x != y).any(1).reshape(mip.height // 4, mip.width // 4)
            assert not (changed & ~_pool(m, t.mips[0].width // mip.width * 4)).any(), (name, k)


def test_recolored_base_same_geometry_and_paint(tmp_path, built, mask):
    base = gl.recolored_base(str(tmp_path / 'base' / gl.CHAR))
    out = go.build(str(tmp_path / 'ofuda' / gl.CHAR), base)
    gl.assert_package_ok(out, base, allowed=ALLOWED)
    a, b = gl.Edit.load(built, gl.HAT), gl.Edit.load(out, gl.HAT)
    for k in ('P', 'T', 'SK', 'UV', 'PM', 'tris', 'adj'):
        assert np.array_equal(getattr(a, k), getattr(b, k)), k
    da, db = _decoded(Package.load(built), 'Raiden_B_DIFF'), _decoded(Package.load(out), 'Raiden_B_DIFF')
    inner = mask & ~gh.dilate(~mask, 4)
    assert inner.sum() > 1000 and np.abs(da[inner, :3] - db[inner, :3]).max() <= 3


def test_second_ofuda_raises(built, tmp_path):
    out = tmp_path / 'again' / gl.CHAR
    with pytest.raises(ValueError, match='занят'):
        go.build(str(out), built)
    assert not out.exists()


def test_too_big_raises(monkeypatch, tmp_path):
    monkeypatch.setattr(go, 'SEGMENTS', 40)
    out = tmp_path / 'big' / gl.CHAR
    with pytest.raises(ValueError, match='не влезает'):
        go.build(str(out), gl.ORIG)
    assert not out.exists()
