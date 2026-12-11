import hashlib
import os

import numpy as np
import pytest
from PIL import Image

import gear_hat as gh
import gear_lib as gl
import gear_ofuda as go
import gear_ofuda3 as g3
import mkx_hvs
import mkx_texture
from mkx_package import Package
from render import unpack_normals


@pytest.fixture(scope='module')
def orig():
    return gl.Edit.load(Package.load(g3.ORIG), g3.HAT)


@pytest.fixture(scope='module')
def built(tmp_path_factory):
    d = tmp_path_factory.mktemp('ofuda3')
    return g3.build(str(d / 'ofuda3' / gl.SCRIPT), g3.ORIG)


@pytest.fixture(scope='module')
def built_ui(tmp_path_factory):
    d = tmp_path_factory.mktemp('ofuda3-ui')
    return g3.build(str(d / 'ofuda3' / gl.UI), gl.UI_ORIG, gl.UI_ORIG)


@pytest.fixture(scope='module')
def hat(built):
    return gl.Edit.load(built, g3.HAT)


@pytest.fixture(scope='module')
def placed(orig):
    return g3.apply(gl.Edit.load(Package.load(g3.ORIG), g3.HAT), orig)


@pytest.fixture(scope='module')
def mask(orig):
    return g3.mask(orig)


def _decoded(pkg, name, level=0):
    t = mkx_texture.read_texture(pkg, name)
    return np.asarray(mkx_texture.decode_mip(pkg, t.mips[level]).convert('RGBA'), int)


def _pool(m, f):
    h, w = m.shape
    return m.reshape(h // f, f, w // f, f).any((1, 3))


def _blocks(m):
    return np.kron(_pool(m, 4), np.ones((4, 4), bool))


def test_original_is_expected():
    with open(g3.ORIG, 'rb') as f:
        assert hashlib.sha256(f.read()).hexdigest().startswith('62d57f59')


def test_package_ok(built):
    assert os.path.getsize(built) == os.path.getsize(g3.ORIG)
    assert gl.startup_hash_ok(built, g3.ORIG)
    changed = gl.assert_package_ok(built, g3.ORIG, g3.ALLOWED, g3.ORIG, (g3.HAT,))
    assert changed == set(g3.ALLOWED)
    assert gl.structure_errors(built, (g3.HAT,)) == []
    # все правки — за замороженной частью пакета (она кончается на 0x14636b распакованных данных)
    pkg = Package.load(g3.ORIG)
    start = mkx_hvs.editable_from(pkg)
    assert start <= 0x14636b
    for name in g3.ALLOWED:
        e = pkg.export(name)
        assert e.offset > start + 0x1000000 and not mkx_hvs.is_frozen(pkg, e.offset, e.offset + e.size), name


def test_main_package_untouched_rules():
    """Основной пакет и его проверки по умолчанию прежние: второй пакет — только через параметр orig."""
    assert gl.startup_hash_ok(gl.ORIG) and not gl.startup_hash_ok(gl.ORIG, g3.ORIG)


def test_only_bridges_change(hat, orig):
    st = gh.stock_of(orig, g3.KEY)
    assert len(st.verts) == 188 and len(st.tri_rows) == 232
    other_v = np.setdiff1d(np.arange(len(orig.P)), st.verts)
    other_r = np.setdiff1d(np.arange(len(orig.tris)), st.tri_rows)
    for k in ('P', 'T', 'SK', 'UV', 'PM'):
        assert np.array_equal(getattr(hat, k)[other_v], getattr(orig, k)[other_v]), k
    assert np.array_equal(hat.tris[other_r], orig.tris[other_r]) and np.array_equal(hat.adj[other_r], orig.adj[other_r])
    assert len(gl.stock_left(hat, orig, st).verts) == 0
    assert len(gl.stock_left(hat, orig, gh.stock_of(orig, 'crest')).verts) == 206


def test_written_like_apply(hat, placed):
    v, r = placed.rest.placed_verts, placed.rest.placed_rows
    d = placed.detail
    assert len(d.pos) == 72 and len(d.tris) == 60
    assert np.allclose(hat.P[v], d.pos, atol=1e-4)
    assert np.array_equal(hat.tris[r], v[d.tris[:, [0, 2, 1]]])
    assert (hat.SK[v] == hat.SK[0]).all()


def test_shape_whole_white_strips(placed):
    """Те же три полоски, что на основной шляпе, но целые: 7,2 / 9 / 7,8 см, низ ровный во всю ширину."""
    d = placed.detail
    assert [s.length for s in placed.strips] == list(go.WHOLE_LENGTHS) == [7.2, 9.0, 7.8]
    for s in placed.strips:
        for layer in (s.front, s.back):
            p = d.pos[layer]
            top, bottom = p[s.rows == 0], p[s.rows == s.rows.max()]
            assert len(top) == len(bottom) == 2
            assert np.isclose(np.linalg.norm(top[0] - top[-1]), go.WIDTH, atol=1e-3)
            assert np.isclose(np.linalg.norm(bottom[0] - bottom[-1]), go.WIDTH, atol=1e-3)
            assert np.isclose(np.linalg.norm(bottom - top.mean(0), axis=1).max(), s.length, atol=0.1)
        nf, nb = d.nrm[s.front], d.nrm[s.back]
        assert (np.sum(nf * nb, axis=1) < -0.99).all()
        assert np.allclose(np.sum((d.pos[s.front] - d.pos[s.back]) * nf, axis=1), go.THICK, atol=1e-3)
        radial = d.pos[s.front][:, :2] / np.linalg.norm(d.pos[s.front][:, :2], axis=1, keepdims=True)
        assert (np.sum(nf[:, :2] * radial, axis=1) > 0.6).all()


def test_radius_and_azimuth(placed):
    """Верхняя кромка — на 29 см от оси (у основной 24,5), середина тройки — на 118°, шаг 4,2 см по дуге."""
    d = placed.detail
    mids = []
    for s in placed.strips:
        top = d.pos[np.concatenate([s.front[s.rows == 0], s.back[s.rows == 0]])].mean(0)
        assert abs(np.hypot(top[0], top[1]) - g3.RADIUS) < 0.15
        mids.append(np.degrees(np.arctan2(top[1], top[0])))
    assert abs(mids[1] - go.AZIMUTH_DEG) < 0.5
    assert np.allclose(np.diff(np.radians(mids)) * g3.RADIUS, go.SPACING, atol=0.15)


def test_hang_under_brim_fully_visible(placed, orig):
    """Верх утоплен в поля, остальное — под полями; и ниже опущенной кромки полей (её низ на этом азимуте около
    −0,25 см), то есть полоски не прячутся за ней, как на радиусе основной шляпы."""
    sh = gh.Shell(orig)
    d = placed.detail
    for s in placed.strips:
        c = d.pos[np.concatenate([s.front, s.back])].mean(0)
        assert c[0] < -5 and c[1] > 5
        for layer in (s.front, s.back):
            for p, row in zip(d.pos[layer], s.rows):
                az, r = np.arctan2(p[1], p[0]), np.hypot(p[0], p[1])
                under, over = sh.underside(az, r), sh.top(az, r)
                if row == 0:
                    assert under < p[2] < over
                else:
                    assert p[2] < under - 0.1
        top = d.pos[np.concatenate([s.front, s.back])][:, 2].max()
        assert top < 0.6


def test_inside_bounds(hat, orig):
    """Все вершины шляпы — внутри её коробки Bounds; коробка считается, как в оригинале (по размаху вершин, сфера —
    полудиагональ), и только опустилась вниз под полоски."""
    (lo0, hi0), r0 = gl.mesh_bounds(orig), gl.bounds_radius(orig)
    P0 = orig.P.astype('f8')
    assert np.allclose(lo0, P0.min(0), atol=1e-3) and np.allclose(hi0, P0.max(0), atol=1e-3)
    assert np.isclose(r0, np.linalg.norm((hi0 - lo0) / 2), atol=1e-3)
    (lo, hi), r = gl.mesh_bounds(hat), gl.bounds_radius(hat)
    P = hat.P.astype('f8')
    assert (P >= lo - 1e-4).all() and (P <= hi + 1e-4).all()
    assert np.allclose(lo, P.min(0), atol=1e-3) and np.allclose(hi, P.max(0), atol=1e-3)
    assert np.isclose(r, np.linalg.norm((hi - lo) / 2), atol=1e-3)
    assert np.allclose(lo[:2], lo0[:2], atol=1e-4) and np.allclose(hi, hi0, atol=1e-4)
    assert -10.0 < lo[2] < lo0[2] - 5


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
    d = placed.detail
    for s in placed.strips:
        for layer in (s.front, s.back):
            right = np.cross(d.nrm[layer].mean(0), [0, 0, 1.0])
            assert np.corrcoef(d.pos[layer] @ right, placed.across[layer])[0, 1] > 0.99


def test_clear_of_body(built, hat, placed):
    m = g3.model(built)
    body = gl.Edit.load(gl.ORIG, gl.BODY)
    rows = np.concatenate([gl.section_rows(body, i) for i in gh.ATLAS_SECTIONS])
    for pose in (None, gl.POSES['arms_up'], gl.POSES['arms_down'], gh.TILT_POSE):
        P, _, HP, _ = m.posed(pose)
        pts = gh.surface_points(HP, placed.rest.placed_rows, hat.tris, 4)
        tri = P[m.tris[rows]]
        near = (tri.min(1) < pts.max(0) + 5).all(1) & (tri.max(1) > pts.min(0) - 5).all(1)
        if near.any():
            assert gh.min_distance(pts, tri[near]).min() > go.HOOD_GAP


def test_paper_in_free_corner(placed, mask, orig):
    """Бумага — в свободном левом верхнем углу атласа 512, вместе с разгоном не задевает точек шляпы; развёртка
    полосок — внутри прямоугольников, 10 точек на см поперёк."""
    cov = g3.covered(orig)
    assert not (mask & cov).any()
    assert not (gh.dilate(mask, 2) & cov).any()
    ys, xs = np.nonzero(mask)
    assert xs.max() < 250 and ys.max() < 70
    d = placed.detail
    under = gl.texel_mask(d.uv0, d.tris, g3.ATLAS)
    assert not (under & ~mask).any()
    for s in placed.strips:
        for layer, rect in ((s.front, g3.FRONT_RECT), (s.back, g3.BACK_RECT)):
            uv = d.uv0[layer] * g3.ATLAS
            assert (uv[:, 0] >= rect[0] - 1e-3).all() and (uv[:, 0] <= rect[2] + 1e-3).all()
            assert (uv[:, 1] >= rect[1] - 1e-3).all() and (uv[:, 1] <= rect[3] + 1e-3).all()
            assert np.ptp(uv[:, 1]) / go.WIDTH >= 9.5
    # вторая развёртка равна первой, как у оболочки этой шляпы
    assert np.allclose(d.uv1, d.uv0)


def test_mask_saved(built, mask):
    saved = np.asarray(Image.open(os.path.join(os.path.dirname(built), f'{g3.KEY}.png'))) > 127
    assert saved.shape == (g3.ATLAS, g3.ATLAS) and np.array_equal(saved, mask)


def test_white_paper_with_red_marks(built, placed):
    """Бумага — белая (PAPER_RGB основной), знаки красные; угля и подпалин нет."""
    diff = _decoded(Package.load(built), g3.DIFF)[..., :3]
    d = placed.detail
    for s in placed.strips:
        for layer in (s.front, s.back):
            m = gl.texel_mask(d.uv0, d.tris[np.isin(d.tris, layer).all(1)], g3.ATLAS)
            px = diff[m]
            red = (px[:, 0] > 110) & (px[:, 1] < 80) & (px[:, 2] < 80)
            assert 0.03 < red.mean() < 0.3
            assert np.abs(np.median(px[~red], 0) - go.PAPER_RGB).max() <= 8
            assert not (px.max(1) < 70).any()


def test_norm_flat_and_pmsk_layer(built, mask):
    """Под бумагой нормаль плоская, Pmsk: G = 0 (не светится), A и B = 255 (проба запасного слоя, PAPER_PMSK);
    R и альфа Norm не тронуты (шум блоков BC7 — не больше двух единиц)."""
    pkg, o = Package.load(built), Package.load(g3.ORIG)
    norm, norm0 = _decoded(pkg, g3.NORM), _decoded(o, g3.NORM)
    assert np.abs(norm[mask, :3] - g3.FLAT_NORMAL).max() <= 3
    assert np.abs(norm[..., 3] - norm0[..., 3]).max() <= 2
    pm, pm0 = _decoded(pkg, g3.PMSK), _decoded(o, g3.PMSK)
    assert g3.PAPER_PMSK == {1: 0, 2: 255, 3: 255}
    for ch, value in g3.PAPER_PMSK.items():
        assert np.abs(pm[mask, ch] - value).max() <= 2, ch
    assert np.abs(pm[..., 0] - pm0[..., 0]).max() <= 2
    # альфа Diff (затенение) не рисуется, но блок BC7 сжимает её вместе с цветом: под красными знаками сдвиг до 17
    da = np.abs(_decoded(pkg, g3.DIFF)[..., 3] - _decoded(o, g3.DIFF)[..., 3])
    assert da[mask].max() <= 20 and np.percentile(da[mask], 99) <= 8
    assert not (da > 0)[~_blocks(mask)].any()


def _assert_blocks_under_paint(orig_path, built_path, mask):
    a, b = Package.load(orig_path), Package.load(built_path)
    for name in g3.TEXTURES:
        t = mkx_texture.read_texture(a, name)
        assert t.mips[0].width == g3.ATLAS
        for k, mip in enumerate(t.mips):
            if mip.width < 4:
                break
            x = np.frombuffer(a.data, 'u1')[mip.offset:mip.offset + mip.size].reshape(-1, 16)
            y = np.frombuffer(b.data, 'u1')[mip.offset:mip.offset + mip.size].reshape(-1, 16)
            changed = (x != y).any(1).reshape(mip.height // 4, mip.width // 4)
            assert not (changed & ~_pool(mask, t.mips[0].width // mip.width * 4)).any(), (name, k)
            if k < 3:
                assert changed.any(), (name, k)


def test_texture_blocks_change_only_under_paint(built, mask):
    _assert_blocks_under_paint(g3.ORIG, built, mask)


def test_paint_on_hat_texels_unchanged(built, orig):
    """Точки атласа под треугольниками шляпы (кроме забранных перемычек) — как в оригинале на верхнем уровне."""
    cov = g3.covered(orig)
    pkg, o = Package.load(built), Package.load(g3.ORIG)
    for name in g3.TEXTURES:
        assert np.array_equal(_decoded(pkg, name)[cov], _decoded(o, name)[cov]), name


def test_deterministic(built, tmp_path):
    again = g3.build(str(tmp_path / 'again' / gl.SCRIPT), g3.ORIG)
    with open(built, 'rb') as a, open(again, 'rb') as b:
        assert a.read() == b.read()


def test_second_build_raises(built, tmp_path):
    out = tmp_path / 'again' / gl.SCRIPT
    with pytest.raises(ValueError, match='занят'):
        g3.build(str(out), built)
    assert not out.exists()


# --- копия шляпы на экране выбора (UI_PS_RAIDEN_SCRIPTASSETS) ---

def test_ui_original_is_expected():
    with open(gl.UI_ORIG, 'rb') as f:
        assert hashlib.sha256(f.read()).hexdigest().startswith('9213631f')


def test_ui_hat_is_the_same_hat():
    """Предпосылка одной сборки на оба пакета: у копии шляпы те же вершины, кости, развёртка, соседство, секции, чанки,
    Bounds и все уровни трёх текстур, а объекты тех же размеров."""
    a, b = Package.load(g3.ORIG), Package.load(gl.UI_ORIG)
    ha, hb = gl.Edit.load(a, g3.HAT), gl.Edit.load(b, g3.HAT)
    for k in ('P', 'T', 'SK', 'UV', 'PM', 'tris', 'adj'):
        assert np.array_equal(getattr(ha, k), getattr(hb, k)), k
    assert ha.names == hb.names
    assert gl._mesh_counts(a, g3.HAT)[:8] == gl._mesh_counts(b, g3.HAT)[:8]
    assert np.array_equal(np.concatenate(gl.mesh_bounds(ha)), np.concatenate(gl.mesh_bounds(hb)))
    for name in g3.ALLOWED + ('Raiden_A_Hat_Trait3_MIC',):
        assert a.export(name).size == b.export(name).size, name
    for name in g3.TEXTURES:
        ta, tb = mkx_texture.read_texture(a, name), mkx_texture.read_texture(b, name)
        assert len(ta.mips) == len(tb.mips) == 8
        for x, y in zip(ta.mips, tb.mips):
            assert (x.width, x.height, x.size) == (y.width, y.height, y.size)
            assert bytes(a.data[x.offset:x.offset + x.size]) == bytes(b.data[y.offset:y.offset + y.size]), name


def test_ui_package_ok(built_ui):
    """Размер, хеш запуска (игра его у ui_ не сверяет, но держим), сводка и таблицы, счётчики и раскладка меша как
    у оригинала; изменены только шляпа и три её текстуры, все — за проверяемой частью пакета."""
    assert os.path.getsize(built_ui) == os.path.getsize(gl.UI_ORIG)
    assert gl.startup_hash_ok(built_ui, gl.UI_ORIG)
    assert not mkx_hvs.is_checked('Asset/' + gl.UI)
    assert gl.tables(built_ui) == gl.tables(gl.UI_ORIG)
    changed = gl.assert_package_ok(built_ui, gl.UI_ORIG, g3.ALLOWED, gl.UI_ORIG, (g3.HAT,))
    assert changed == set(g3.ALLOWED)
    assert gl.changed_exports(gl.UI_ORIG, built_ui) == set(g3.ALLOWED)
    assert gl.structure_errors(built_ui, (g3.HAT,)) == []
    pkg = Package.load(gl.UI_ORIG)
    start = mkx_hvs.editable_from(pkg)
    for name in g3.ALLOWED:
        e = pkg.export(name)
        assert e.offset > start and not mkx_hvs.is_frozen(pkg, e.offset, e.offset + e.size), name


def test_ui_texture_blocks_change_only_under_paint(built_ui, mask):
    _assert_blocks_under_paint(gl.UI_ORIG, built_ui, mask)


def test_ui_same_item_as_in_battle(built, built_ui):
    """Главная проверка: изменённые объекты экрана выбора байт в байт как в собранном боевом пакете везде, кроме
    байт, где различались и оригиналы, — там они как в оригинале UI_PS. То есть на экране выбора та же вещь."""
    assert g3.ui_mismatches(built, built_ui) == []
    # и проверка не слепая: вещь из боевого пакета в оригинале UI_PS не найдётся
    assert g3.ui_mismatches(built, gl.UI_ORIG)


def test_ui_wrong_original_raises(tmp_path):
    """Пакет экрана выбора с оригиналом боевого по умолчанию не собирается: другой размер."""
    out = tmp_path / 'wrong' / gl.UI
    with pytest.raises(AssertionError):
        g3.build(str(out), gl.UI_ORIG)
    assert not out.exists()
