import os

import numpy as np
import pytest
from PIL import Image

import gear_hat as gh
import gear_lib as gl
import gear_ofuda as go
import gear_scorch as gs
import mkx_texture
from mkx_package import Package
from render import unpack_normals

ALLOWED = (gl.HAT,) + gl.TEXTURES
# Доля обугленного (уголь или прореха) по точкам атласа видимой оболочки. Эскиз даёт 27,6 %: край полей от 0,9
# радиуса (около 20 % точек — поля широкие и снизу, и сверху), вершина и следы с прорехами. Меньше 20 % — края
# не читаются обугленными, шляпа выглядит просто грязной; больше 35 % — уголь съедает солому, и следы молний
# сливаются с тёмным краем
CHARRED_RANGE = (0.20, 0.35)


@pytest.fixture(scope='module')
def orig():
    return gl.Edit.load(Package.load(gl.ORIG), gl.HAT)


@pytest.fixture(scope='module')
def body():
    return gl.Edit.load(Package.load(gl.ORIG), gl.BODY)


@pytest.fixture(scope='module')
def built(tmp_path_factory):
    d = tmp_path_factory.mktemp('scorch')
    return gs.build(str(d / 'scorch' / gl.CHAR), gl.ORIG)


@pytest.fixture(scope='module')
def fld():
    return gs.field()


@pytest.fixture(scope='module')
def pat(fld):
    return gs.pattern(fld)


@pytest.fixture(scope='module')
def mask(orig, body):
    return gs.mask(orig, body)


@pytest.fixture(scope='module')
def on_ofuda(tmp_path_factory):
    """Талисманы, потом шляпа поверх них: (пакет талисманов, пакет с обеими вещами)."""
    d = tmp_path_factory.mktemp('scorch-on-ofuda')
    base = go.build(str(d / 'ofuda' / gl.CHAR), gl.ORIG)
    return base, gs.build(str(d / 'scorch' / gl.CHAR), base)


@pytest.fixture(scope='module')
def hat(built):
    return gl.Edit.load(built, gl.HAT)


@pytest.fixture(scope='module')
def shell(orig):
    """Вершины оболочки: номера, положения в оригинале, радиус и азимут (град, 0..360)."""
    v = gs.shell_verts(orig)
    p = orig.P[v].astype('f8')
    return v, p, np.hypot(p[:, 0], p[:, 1]), np.degrees(np.arctan2(p[:, 1], p[:, 0])) % 360


def _decoded(pkg, name, level=0):
    t = mkx_texture.read_texture(pkg, name)
    return np.asarray(mkx_texture.decode_mip(pkg, t.mips[level]).convert('RGBA'), int)


def _pool(m, f):
    h, w = m.shape
    return m.reshape(h // f, f, w // f, f).any((1, 3))


def _mip_bytes(pkg, name):
    p = Package.load(pkg) if isinstance(pkg, str) else pkg
    return [bytes(p.data[m.offset:m.offset + m.size]) for m in mkx_texture.read_texture(p, name).mips]


def test_package_ok(built):
    assert os.path.getsize(built) == os.path.getsize(gl.ORIG)
    assert gl.startup_hash_ok(built)
    assert gl.structure_errors(built) == []
    assert gl.assert_package_ok(built, gl.ORIG, allowed=ALLOWED) == {gl.HAT, 'Raiden_B_DIFF'}


@pytest.mark.parametrize('which', ['orig', 'ofuda'])
def test_norm_pmsk_untouched_and_only_shell_moves(which, built, on_ofuda, orig):
    """Norm и Pmsk байт в байт; в меше шляпы меняются только положения и нормали вершин оболочки, развёртка,
    кости, номера точек, треугольники и соседство — нет."""
    base, out = (gl.ORIG, built) if which == 'orig' else on_ofuda
    assert gl.changed_exports(base, out) == {gl.HAT, 'Raiden_B_DIFF'}
    for name in ('Raiden_B_Norm', 'Raiden_B_Pmsk'):
        assert _mip_bytes(base, name) == _mip_bytes(out, name), name
    a, b = gl.Edit.load(base, gl.HAT), gl.Edit.load(out, gl.HAT)
    for k in ('SK', 'UV', 'PM', 'tris', 'adj'):
        assert np.array_equal(getattr(a, k), getattr(b, k)), k
    rest = np.setdiff1d(np.arange(len(a.P)), gs.shell_verts(orig))
    for k in ('P', 'T'):
        assert np.array_equal(getattr(a, k)[rest], getattr(b, k)[rest]), k
    assert not np.array_equal(a.P, b.P)


def test_mask_saved(built, mask):
    saved = np.asarray(Image.open(os.path.join(os.path.dirname(built), 'scorch.png'))) > 127
    assert np.array_equal(saved, mask)


def test_mask_is_shell_and_rim(mask, fld, orig, body):
    """Под треугольниками маска — только точки видимой оболочки шляпы; остальное — кайма разгона в пустое место
    не шире BLEED_PX и только у краски."""
    cov = gh.covered_mask(orig, body)
    assert not (mask & cov & ~fld.mask).any()
    rim = mask & ~cov
    assert rim.any() and not (rim & ~gh.dilate(mask & cov, gh.BLEED_PX)).any()
    others = gh.covered_mask(orig, body, exclude_rows=gs.shell_rows(orig))
    assert not (mask & others & ~fld.mask).any()
    assert not (mask & go.mask(orig)).any()


def test_paint_only_in_mask(built, mask):
    """Верхний уровень Diff: изменённая точка лежит в маске или в задетом маской блоке BC7 4 × 4; и почти вся
    маска изменена — маска не шире краски."""
    d = np.abs(_decoded(Package.load(built), 'Raiden_B_DIFF') - _decoded(Package.load(gl.ORIG), 'Raiden_B_DIFF')).max(-1)
    blocks = np.kron(_pool(mask, 4), np.ones((4, 4), bool))
    assert not ((d > 0) & ~blocks).any()
    assert (d > 0)[mask].mean() > 0.99


def test_texture_blocks_change_only_under_paint(built, mask):
    """Вне шляпы и каймы ни один блок BC7 не меняется ни на одном уровне."""
    a, b = Package.load(gl.ORIG), Package.load(built)
    t = mkx_texture.read_texture(a, 'Raiden_B_DIFF')
    for k, mip in enumerate(t.mips):
        if mip.width < 4:
            break
        x = np.frombuffer(a.data, 'u1')[mip.offset:mip.offset + mip.size].reshape(-1, 16)
        y = np.frombuffer(b.data, 'u1')[mip.offset:mip.offset + mip.size].reshape(-1, 16)
        changed = (x != y).any(1).reshape(mip.height // 4, mip.width // 4)
        assert not (changed & ~_pool(mask, t.mips[0].width // mip.width * 4)).any(), k


def test_ofuda_paper_kept(on_ofuda, orig):
    """Шляпа поверх талисманов: точки бумаги и её каймы на верхнем уровне Diff не меняются."""
    base, out = on_ofuda
    om = go.mask(orig)
    d = np.abs(_decoded(Package.load(out), 'Raiden_B_DIFF') - _decoded(Package.load(base), 'Raiden_B_DIFF')).max(-1)
    assert not (d > 0)[om].any()


def test_field_covers_visible_shell(fld, orig):
    rows = gs.shell_rows(orig)
    assert len(rows) > 2000
    assert np.array_equal(fld.mask, gl.texel_mask(orig.UV[:, :2], orig.tris[rows], gh.ATLAS))
    assert np.isfinite(fld.pos).all() and np.isfinite(fld.nz).all()
    # точки, задетые только краем, — тонкая кайма островов
    assert fld.filled < 0.01 * len(fld.ys)
    # вершина конуса на оси шляпы, поля — около 28 см
    assert np.hypot(*fld.apex[:2]) < 0.5 and 26 < fld.rmax < 30


def test_shared_texels_top_wins(fld):
    """Общие точки развёртки (на них ложатся и верх, и низ полей) — у верха: следы молний по ним идут сверху."""
    assert 0 < fld.contested.sum() < 0.001 * len(fld.ys)
    assert (fld.nz[fld.contested] > 0).all()


def test_shared_texels_rule_is_order_free(fld, monkeypatch):
    """Правило не зависит от порядка треугольников: оборот строк даёт то же поле."""
    rows = gs.shell_rows

    monkeypatch.setattr(gs, 'shell_rows', lambda orig: rows(orig)[::-1])
    gs.field.cache_clear()
    try:
        rev = gs.field()
    finally:
        monkeypatch.undo()
        gs.field.cache_clear()
    assert np.array_equal(rev.ys, fld.ys) and np.array_equal(rev.xs, fld.xs)
    top = rev.nz > 0
    assert np.array_equal(top, fld.nz > 0)
    assert np.allclose(rev.pos[rev.contested], fld.pos[fld.contested], atol=1e-3)


def test_charred_share(fld, pat):
    share = gs.charred_share(fld, pat)
    assert CHARRED_RANGE[0] <= share <= CHARRED_RANGE[1], share


def test_looks_like_mock(fld, pat):
    """Рисунок эскиза: обуглены край полей и вершина, середина конуса — солома со следами молний."""
    t = np.hypot(fld.pos[:, 0] - fld.apex[0], fld.pos[:, 1] - fld.apex[1]) / fld.rmax
    edge, crown, middle = t > 0.97, t < 0.06, (t > 0.3) & (t < 0.7)
    assert pat.charred[edge].mean() > 0.95 and pat.charred[crown].mean() > 0.95
    assert 0.03 < pat.charred[middle].mean() < 0.2
    # следы молний — только сверху
    under = middle & (fld.nz <= 0)
    assert not under.any() or pat.charred[under].mean() < 0.01
    b = gs.bolts(fld.apex, fld.rmax)
    assert [k for k, _ in b].count('ствол') == 4 and [k for k, _ in b].count('ветка') == 8
    for kind, p in b:
        p = np.array(p)
        assert p[:, 2].max() <= gs.BOLT_END[1] + 1e-9
        if kind == 'ствол':
            assert p[0, 2] == gs.BOLT_START and p[-1, 2] >= gs.BOLT_END[0] - 1e-9
    # прорехи — сквозь поля: и сверху, и снизу есть точки почти чёрного цвета
    for th0, t0, rad in gs.HOLES:
        c = fld.apex[:2] + t0 * fld.rmax * np.array([np.cos(th0), np.sin(th0)])
        near = np.hypot(*(fld.pos[:, :2] - c).T) < rad * 0.5
        for side in (fld.nz > 0, fld.nz <= 0):
            assert (pat.hole[near & side] > 0.9).any(), (th0, side.mean())


def test_holes_clear_of_ofuda(fld, orig):
    """Прорехи с обугленной каймой не ложатся туда, где из-под полей висят талисманы."""
    d = go.shape(orig).detail.pos
    for th0, t0, rad in gs.HOLES:
        c = fld.apex[:2] + t0 * fld.rmax * np.array([np.cos(th0), np.sin(th0)])
        outer = rad * (1 + gs.HOLE_JAG) + gs.HOLE_RIM
        assert np.hypot(*(d[:, :2] - c).T).min() > outer + 2.0, th0


def test_sags_in_range(hat, shell):
    """3–5 просадок края 0,6–1,5 см; вне них край по высоте не двигается."""
    v, p, r, az = shell
    assert 3 <= len(gs.SAGS) <= 5
    dz = hat.P[v, 2].astype('f8') - p[:, 2]
    assert (dz <= 0).all()
    rim = r > 24.0
    near = np.zeros(len(v), bool)
    for c, depth, hw in gs.SAGS:
        sec = rim & (np.abs(gs._wrap_deg(az - c)) < hw)
        near |= np.abs(gs._wrap_deg(az - c)) < hw
        assert 0.6 <= -dz[sec].min() <= 1.5, (c, -dz[sec].min())
    # к центру затухает: у середины конуса (r ≤ 15 см) высота та же
    assert (dz[~near] == 0).all() and (dz[r <= gs.SAG_RADII[0]] == 0).all()


def test_bites_in_range(hat, shell):
    """3–5 выщербин: край втягивается на 1–2,5 см по дуге 3–6 см (ширина на половине глубины); две — у прорех
    4,35 и 0,95 рад."""
    v, p, r, az = shell
    assert 3 <= len(gs.BITES) <= 5
    q = hat.P[v].astype('f8')
    dr = r - np.hypot(q[:, 0], q[:, 1])
    assert (dr >= -1e-4).all()
    th = np.arange(0, 360, 0.02)
    prof = gs.bite_depth(th)
    for c, depth, back, fwd in gs.BITES:
        sec = (r > 25.0) & (np.abs(gs._wrap_deg(az - c)) < 12)
        assert 1.0 <= dr[sec].max() <= 2.5, (c, dr[sec].max())
        half = (np.abs(gs._wrap_deg(th - c)) < 20) & (prof >= depth / 2)
        arc = half.sum() * 0.02 * np.pi / 180 * gs.RIM_R
        assert 3.0 <= arc <= 6.0, (c, arc)
    for th0, t0, rad in gs.HOLES[1:]:
        reach = rad * (1 + gs.HOLE_JAG) + gs.HOLE_RIM
        gap = min(abs(gs._wrap_deg(np.degrees(th0) - c)) for c, *_ in gs.BITES) * np.pi / 180 * gs.RIM_R
        assert gap <= reach, th0


def test_ofuda_sector_still(hat, orig, shell):
    """Сектор талисманов (их азимуты и запас) не двигается: положения и нормали вершин оболочки там — байт в байт."""
    v, p, r, az = shell
    lo, hi = gs.keep_sector()
    d = go.shape(orig).detail.pos
    strip_az = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
    assert lo + 5 < strip_az.min() and strip_az.max() < hi - 5
    sec = (az > lo) & (az < hi)
    assert sec.sum() > 50
    assert np.array_equal(hat.P[v[sec]], orig.P[v[sec]]) and np.array_equal(hat.T[v[sec]], orig.T[v[sec]])


def test_ofuda_tops_inside_sculpted_brim(on_ofuda, orig):
    """Шляпа поверх талисманов: верхняя кромка полосок по-прежнему утоплена в поля."""
    _, out = on_ofuda
    e = gl.Edit.load(out, gl.HAT)
    sh = gh.Shell(orig)
    sh.T = e.P.astype('f8')[orig.tris[gh.frame(orig).shell].astype('i8')]
    placed = go.apply(gl.Edit.load(Package.load(gl.ORIG), gl.HAT), orig)
    for st in placed.strips:
        for layer in (st.front, st.back):
            for q in e.P[placed.rest.placed_verts[layer[st.rows == 0]]].astype('f8'):
                az, rr = np.arctan2(q[1], q[0]), np.hypot(q[0], q[1])
                assert sh.underside(az, rr) < q[2] < sh.top(az, rr)


def test_hat_mesh_any_order_with_ofuda(on_ofuda, built, tmp_path):
    """Талисманы поверх шляпы и шляпа поверх талисманов — один и тот же меш шляпы."""
    _, ab = on_ofuda
    ba = go.build(str(tmp_path / 'ba' / gl.CHAR), built)
    x, y = gl.Edit.load(ab, gl.HAT), gl.Edit.load(ba, gl.HAT)
    for k in ('P', 'T', 'SK', 'UV', 'PM', 'tris', 'adj'):
        assert np.array_equal(getattr(x, k), getattr(y, k)), k


@pytest.mark.parametrize('which', ['orig', 'ofuda'])
def test_inside_bounds(which, built, on_ofuda, orig):
    """Все вершины шляпы — внутри исходной коробки Bounds (кроме талисманов: они висят ниже неё с задачи 5)."""
    out = built if which == 'orig' else on_ofuda[1]
    e = gl.Edit.load(out, gl.HAT)
    lo, hi = gs.mesh_bounds(orig)
    keep = np.ones(len(e.P), bool)
    if which == 'ofuda':
        keep[go.apply(gl.Edit.load(Package.load(gl.ORIG), gl.HAT), orig).rest.placed_verts] = False
    q = e.P[keep].astype('f8')
    assert (q >= lo - 1e-4).all() and (q <= hi + 1e-4).all()
    moved = np.any(e.P != orig.P, axis=1) & keep
    assert moved.any() and (e.P[moved] >= lo).all() and (e.P[moved] <= hi).all()


def test_seam_twins_together(hat, orig, shell):
    """Вершины-двойники на швах развёртки (одна точка, разные развёртки) после лепки — снова в одной точке."""
    v = shell[0]
    g = gl._position_groups(orig.P[v])
    cnt = np.bincount(g)
    moved = np.any(hat.P[v] != orig.P[v], axis=1)
    twins = 0
    for k in np.where(cnt > 1)[0]:
        m = v[g == k]
        assert (hat.P[m] == hat.P[m[0]]).all()
        twins += bool(moved[g == k].any())
    assert twins > 20


def test_no_flipped_faces(hat, orig):
    """Грани оболочки не выворачиваются и не схлопываются; нормали вершин повёрнуты вместе с гранями."""
    t = orig.tris[gh.frame(orig).shell].astype('i8')

    def faces(P):
        P = P.astype('f8')
        f = -np.cross(P[t[:, 1]] - P[t[:, 0]], P[t[:, 2]] - P[t[:, 0]])
        return f, np.linalg.norm(f, axis=1)

    (f0, a0), (f1, a1) = faces(orig.P), faces(hat.P)
    ok = a0 > 1e-6
    assert (np.sum(f0[ok] * f1[ok], 1) / (a0[ok] * a1[ok]) > 0.5).all()
    assert (a1[ok] / a0[ok] > 0.3).all()
    # нормаль сдвинутой вершины смотрит вдоль своих граней не хуже, чем в оригинале
    moved = np.where(np.any(hat.P != orig.P, axis=1))[0]
    N0, N1 = unpack_normals(orig.T).astype('f8'), unpack_normals(hat.T).astype('f8')
    worse, turned = [], 0
    for vtx in moved:
        rows = np.where((t == vtx).any(1) & ok)[0]
        g0, g1 = f0[rows].sum(0), f1[rows].sum(0)
        c0 = N0[vtx] @ g0 / np.linalg.norm(g0)
        c1 = N1[vtx] @ g1 / np.linalg.norm(g1)
        worse.append(c0 - c1)
        turned += N0[vtx] @ N1[vtx] < np.cos(np.radians(5))
    assert max(worse) < 0.05 and turned > 20


def test_second_scorch_raises(built, tmp_path):
    out = tmp_path / 'again' / gl.CHAR
    with pytest.raises(ValueError, match='уже опалена'):
        gs.build(str(out), built)
    assert not out.exists()


def test_deterministic(built, tmp_path):
    again = gs.build(str(tmp_path / 'again' / gl.CHAR), gl.ORIG)
    with open(built, 'rb') as a, open(again, 'rb') as b:
        assert a.read() == b.read()


def test_straw_of_other_items_unchanged(built, orig):
    """Наплечники, наручи, поножи и пояс берут цвет соломы с конуса шляпы основы: на опалённой шляпе он тот же,
    иначе вещи зависели бы от порядка слоёв."""
    import gear_belt as gb
    import gear_pads as gp
    import gear_wraps as gw
    a, b = (gl.read_textures(p, ['Raiden_B_DIFF'])['Raiden_B_DIFF'] for p in (gl.ORIG, built))
    assert np.array_equal(gb.straw_color(a), gb.straw_color(b))
    # наплечники берут конус по мешу шляпы основы: лепка не меняет, какие треугольники в него входят
    assert np.array_equal(gp.straw_color(a, orig), gp.straw_color(b, gl.Edit.load(built, gl.HAT)))
    assert np.array_equal(gw.hat_straw(a), gw.hat_straw(b))
    assert gb.straw_mask().sum() > 100000 and np.array_equal(gw.hat_straw(a), [63, 57, 33])
