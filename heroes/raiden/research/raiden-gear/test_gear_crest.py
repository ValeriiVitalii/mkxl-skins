import os

import numpy as np
import pytest
from PIL import Image

import gear_crest as gc
import gear_hat as gh
import gear_lib as gl
import mkx_texture
from mkx_package import Package
from render import unpack_normals

ALLOWED = (gl.HAT,) + gl.TEXTURES


@pytest.fixture(scope='module')
def orig():
    return gl.Edit.load(Package.load(gl.ORIG), gl.HAT)


@pytest.fixture(scope='module')
def built(tmp_path_factory):
    d = tmp_path_factory.mktemp('crest')
    return gc.build(str(d / 'crest' / gl.CHAR), gl.ORIG)


@pytest.fixture(scope='module')
def metal(tmp_path_factory):
    d = tmp_path_factory.mktemp('crest-metal')
    return gc.build(str(d / 'crest' / gl.CHAR), gl.ORIG, metal=True)


@pytest.fixture(scope='module')
def hat(built):
    return gl.Edit.load(built, gl.HAT)


@pytest.fixture(scope='module')
def placed(orig):
    """Куда гребень ложится в оригинале: build пишет то же самое."""
    e = gl.Edit.load(Package.load(gl.ORIG), gl.HAT)
    return gc.apply(e, orig)


@pytest.fixture(scope='module')
def mask(orig):
    return gc.mask(orig)


def _decoded(pkg, name, level=0):
    t = mkx_texture.read_texture(pkg, name)
    return np.asarray(mkx_texture.decode_mip(pkg, t.mips[level]).convert('RGBA'), int)


def _pool(m, f):
    h, w = m.shape
    return m.reshape(h // f, f, w // f, f).any((1, 3))


def test_package_ok(built):
    assert os.path.getsize(built) == os.path.getsize(gl.ORIG)
    changed = gl.assert_package_ok(built, gl.ORIG, allowed=ALLOWED)       # меш тела не меняется
    assert gl.HAT in changed and 'Raiden_B_DIFF' in changed and 'Raiden_B_Norm' in changed
    assert gl.BODY not in changed and 'Raiden_B_Pmsk' not in changed


def test_only_top_ring_changes(hat, orig):
    f = gh.frame(orig)
    st = gh.stock_of(orig, 'crest')
    other_v = np.setdiff1d(np.arange(len(orig.P)), st.verts)
    other_r = np.setdiff1d(np.arange(len(orig.tris)), st.tri_rows)
    for k in ('P', 'T', 'SK', 'UV', 'PM'):
        assert np.array_equal(getattr(hat, k)[other_v], getattr(orig, k)[other_v]), k
    assert np.array_equal(hat.tris[other_r], orig.tris[other_r]) and np.array_equal(hat.adj[other_r], orig.adj[other_r])
    # кольцо забрано целиком: живы только треугольники гребня
    live = st.tri_rows[np.ptp(hat.tris[st.tri_rows], axis=1) > 0]
    assert len(np.unique(hat.tris[live])) <= 216 and len(live) == len(gc.detail(orig).tris)
    assert len(gl.stock_left(hat, orig, st).verts) == 0
    assert len(gl.stock_left(hat, orig, gh.stock_of(orig, 'ofuda')).verts) == 188
    assert f.top_ring.tolist() == st.tri_rows.tolist()


def test_written_like_apply(hat, placed):
    v, r = placed.rest.placed_verts, placed.rest.placed_rows
    d = placed.detail
    assert np.allclose(hat.P[v], d.pos, atol=1e-4)
    assert np.array_equal(hat.tris[r], v[d.tris[:, [0, 2, 1]]])
    assert np.allclose(hat.UV[v, :2], d.uv0, atol=2e-3)
    assert (hat.SK[v] == hat.SK[0]).all()                       # жёстко на кости Scale, как вся шляпа


def test_shape(placed):
    d = placed.detail
    bolt = d.pos[placed.bolt]
    # высота молнии около 9 см, толщина 0,6 см, плоскость — поперёк взгляда спереди
    n = placed.bolt_normal
    assert n[0] > 0.95
    h = (bolt - bolt.mean(0)) @ placed.bolt_up
    assert 8.5 < np.ptp(h) < 9.5
    t = (bolt - bolt.mean(0)) @ n
    assert np.isclose(np.ptp(t), gc.BOLT_THICK, atol=1e-3)
    assert 4.5 < np.ptp(bolt[:, 1]) < 6.0
    # спереди по центру: середина молнии и диска на передней линии шляпы
    assert abs(bolt[:, 1].mean()) < 1.0 and abs(placed.disc_center[1]) < 1e-9
    assert bolt[:, 0].min() > 10
    disc = d.pos[placed.disc_rim]
    assert np.allclose(np.linalg.norm(disc - placed.disc_center, axis=1), gc.DISC_RADIUS, atol=0.05)


def test_disc_sits_on_cone_and_bolt_stands_out(placed, orig):
    sh = gh.Shell(orig)
    d = placed.detail
    # нижняя кромка диска утоплена в поверхность конуса на DISC_SINK, без щели
    for p in d.pos[placed.disc_bottom]:
        o, nrm = p + placed.disc_normal * 3, -placed.disc_normal
        t = sh.first(o, nrm)[0]
        gap = 3 - t                       # > 0 — точка под наружной поверхностью
        assert 0.0 < gap < gc.DISC_SINK + 0.05
    # молния выше основания — снаружи конуса: луч вверх ничего не задевает
    bolt = d.pos[placed.bolt]
    tip = bolt[:, 2].min()
    for p in bolt[bolt[:, 2] > tip + 1.0]:
        assert sh.first(p, np.array([0, 0, 1.0])) is None
    # остриё молнии уходит в диск
    assert tip < d.pos[placed.disc_top, 2].max()


def test_faces_outward(hat, placed):
    v, r = placed.rest.placed_verts, placed.rest.placed_rows
    P = hat.P.astype('f8')
    t = hat.tris[r].astype('i8')
    face = -np.cross(P[t[:, 1]] - P[t[:, 0]], P[t[:, 2]] - P[t[:, 0]])      # в буфере обход обратный
    face /= np.linalg.norm(face, axis=1, keepdims=True)
    N = unpack_normals(hat.T)
    for k in range(3):
        assert (np.sum(face * N[t[:, k]], axis=1) > 0.2).all()
    assert (hat.T[v, 3] == 0).all() and np.isin(hat.T[v, 7], (0, 255)).all()
    # молния — замкнутое тело: каждое ребро (по положению) встречается в обе стороны, объём положительный
    d = placed.detail
    bt = d.tris[np.isin(d.tris, placed.bolt).all(1)]
    key = np.unique(np.round(d.pos, 4), axis=0, return_inverse=True)[1].ravel()
    g = key[bt]
    edges = {}
    for a, b, c in g.tolist():
        for e in ((a, b), (b, c), (c, a)):
            edges[e] = edges.get(e, 0) + 1
    assert all(edges.get((b, a), 0) == n for (a, b), n in edges.items())
    p = d.pos[bt]
    assert np.einsum('ij,ij->i', p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() > 0


def test_mask_saved_and_not_shared(built, mask, orig):
    saved = np.asarray(Image.open(os.path.join(os.path.dirname(built), 'crest.png'))) > 127
    assert np.array_equal(saved, mask)
    body = gl.Edit.load(gl.ORIG, gl.BODY)
    f = gh.frame(orig)
    assert not (mask & gh.covered_mask(orig, body, exclude_rows=f.top_ring)).any()
    assert 5000 < mask.sum() < 30000
    # новые треугольники смотрят только в краску гребня
    d = gc.detail(orig)
    under = gl.texel_mask(d.uv0, d.tris, gh.ATLAS)
    assert not (under & ~mask).any()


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
            if k < 3:
                assert changed.sum() > 10, (name, k)


def test_paint_bronze_and_flat_normal(built, mask, placed):
    pkg = Package.load(built)
    diff = _decoded(pkg, 'Raiden_B_DIFF')
    rgb = diff[mask][:, :3]
    r, g, b = np.median(rgb, 0)
    assert r > g > b and 90 < r < 220 and b < 0.6 * r            # бронза: тёплая, синего мало
    under = gl.texel_mask(placed.detail.uv0, placed.detail.tris, gh.ATLAS)
    norm = _decoded(pkg, 'Raiden_B_Norm')[np.kron(under, np.ones((2, 2), bool))]
    assert np.abs(np.median(norm[:, :3], 0) - gh.FLAT_NORMAL).max() <= 3
    pm0, pm1 = _decoded(Package.load(gl.ORIG), 'Raiden_B_Pmsk'), _decoded(pkg, 'Raiden_B_Pmsk')
    assert np.array_equal(pm0, pm1)


def test_metal_differs_only_in_pmsk_alpha_under_crest(built, metal, mask):
    a, b = Package.load(built), Package.load(metal)
    assert gl.changed_exports(a, b) == {'Raiden_B_Pmsk'}
    gl.assert_package_ok(metal, gl.ORIG, allowed=ALLOWED)
    x, y = _decoded(a, 'Raiden_B_Pmsk'), _decoded(b, 'Raiden_B_Pmsk')
    # блоки BC7 под маской перекодированы: R, G, B в них сдвигаются на единицы, но только под гребнем и в
    # пустом месте атласа — точки под чужими треугольниками те же
    orig = gl.Edit.load(gl.ORIG, gl.HAT)
    others = gh.covered_mask(orig, gl.Edit.load(gl.ORIG, gl.BODY), exclude_rows=gh.frame(orig).top_ring)
    rgb = np.abs(x[..., :3] - y[..., :3]).max(-1)
    assert rgb[others].max() <= 2 and rgb[mask].max() <= 12
    diff = np.abs(x[..., 3] - y[..., 3]) > 2
    assert diff.any() and not (diff & ~mask).any()
    assert y[..., 3][mask].min() >= 250
    small = _decoded(b, 'Raiden_B_Pmsk', 2)[..., 3]
    assert np.median(small[_pool(mask, 4) & ~_pool(~mask, 4)]) >= 250


def test_recolored_base_same_geometry_and_paint(tmp_path, built, mask):
    base = gl.recolored_base(str(tmp_path / 'base' / gl.CHAR))
    out = gc.build(str(tmp_path / 'crest' / gl.CHAR), base)
    gl.assert_package_ok(out, base, allowed=ALLOWED)
    a, b = gl.Edit.load(built, gl.HAT), gl.Edit.load(out, gl.HAT)
    for k in ('P', 'T', 'SK', 'UV', 'PM', 'tris', 'adj'):
        assert np.array_equal(getattr(a, k), getattr(b, k)), k
    da, db = _decoded(Package.load(built), 'Raiden_B_DIFF'), _decoded(Package.load(out), 'Raiden_B_DIFF')
    # краска гребня — константы, а не цвета основы; у края маски блок BC7 делят перекрашенные соседи
    inner = mask & ~gh.dilate(~mask, 4)
    assert inner.sum() > 1000 and np.abs(da[inner, :3] - db[inner, :3]).max() <= 3


def test_second_crest_raises(built, tmp_path):
    out = tmp_path / 'again' / gl.CHAR
    with pytest.raises(ValueError, match='занят'):
        gc.build(str(out), built)
    assert not out.exists()


def test_too_big_raises(monkeypatch, tmp_path):
    monkeypatch.setattr(gc, 'DISC_SEGMENTS', 64)
    out = tmp_path / 'big' / gl.CHAR
    with pytest.raises(ValueError, match='не влезает'):
        gc.build(str(out), gl.ORIG)
    assert not out.exists()
