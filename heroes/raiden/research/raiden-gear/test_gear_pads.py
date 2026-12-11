import os
import shutil

import numpy as np
import pytest
from PIL import Image, ImageFilter

import gear_lib as gl
import gear_pads as gp
import mkx_texture
from mkx_package import Package
from render import unpack_normals
from slots import tangent_frames

DIFF, NORM, PMSK = gl.TEXTURES


# --- сборки: по одной на модуль ------------------------------------------------------------------------------

@pytest.fixture(scope='module')
def orig():
    return gl.Edit.load(gl.ORIG, gl.BODY)


@pytest.fixture(scope='module')
def pads(orig):
    return gp.layout(orig)


@pytest.fixture(scope='module')
def built(tmp_path_factory):
    d = tmp_path_factory.mktemp('pads')
    return gp.build(str(d / 'pkg' / gl.CHAR), gl.ORIG)


@pytest.fixture(scope='module')
def edit(built):
    return gl.Edit.load(built, gl.BODY)


@pytest.fixture(scope='module')
def tex0():
    return {k: np.asarray(v).astype(int) for k, v in gl.read_textures(gl.ORIG).items()}


@pytest.fixture(scope='module')
def tex1(built):
    return {k: np.asarray(v).astype(int) for k, v in gl.read_textures(built).items()}


@pytest.fixture(scope='module')
def f2048(orig, pads):
    return gp.field(orig, pads, 2048)


@pytest.fixture(scope='module')
def mask(built):
    return np.asarray(Image.open(os.path.join(os.path.dirname(built), f'{gp.KEY}.png'))) > 0


@pytest.fixture(scope='module')
def heel(orig, pads):
    """Точки шва на пятках с разгоном: Pmsk там тоже пишет вещь «наплечники», хотя в её маске (краска Diff и Norm)
    их нет."""
    return gp.heel_texels(orig, pads, gl.read_textures(gl.ORIG, [PMSK])[PMSK], gl.Edit.load(gl.ORIG, gl.HAT))


def _erode(m, r=1):
    return np.asarray(Image.fromarray(m.astype('u1') * 255).filter(ImageFilter.MinFilter(2 * r + 1))) > 0


def _dilate(m, r=1):
    return np.asarray(Image.fromarray(m.astype('u1') * 255).filter(ImageFilter.MaxFilter(2 * r + 1))) > 0


def _blocks(m):
    """Маска, расширенная до блоков BC7 4×4: блок, задетый краской, перекодируется целиком, и его соседние точки
    чуть меняются (сжатие с потерями)."""
    h, w = m.shape
    b = m.reshape(h // 4, 4, w // 4, 4).any((1, 3))
    return np.repeat(np.repeat(b, 4, 0), 4, 1)


def _moved(a, b):
    return np.where((a.P != b.P).any(1))[0]


# --- поиск вершин и форма --------------------------------------------------------------------------------------

def test_shoulder_verts(orig):
    v = gp.shoulder_verts(orig)
    assert set(v) == {'Left', 'Right'}
    assert len(v['Left']) == len(v['Right']) == 225
    sec0 = gl.section_verts(orig, 0)
    for side, sign in (('Left', -1), ('Right', 1)):
        assert np.isin(v[side], sec0).all()
        assert (orig.P[v[side], 1] * sign > 12).all()
        assert gl.main_bone(orig, v[side]) in {f'{side}{b}' for b in gp.SHOULDER_BONES}
    # стороны — зеркало друг друга
    rows = lambda P: P[np.lexsort(P.T[::-1])]
    a = rows(np.round(orig.P[v['Left']].astype('f8') * [1, -1, 1], 2))
    b = rows(np.round(orig.P[v['Right']].astype('f8'), 2))
    assert np.array_equal(a, b)


def test_arm_frame(orig):
    fr = gp.arm_frames(orig)
    for side, sign in (('Left', -1), ('Right', 1)):
        f = fr[side]
        assert f.d[1] * sign > 0.8 and f.d[2] < -0.3          # рука в позе привязки — наружу и вниз
        assert f.fw[0] > 0.99                                   # θ > 0 — к груди
        assert abs(f.d @ f.up) < 1e-9 and abs(f.d @ f.fw) < 1e-9 and f.up[2] > 0.8
        s, th, r = f.coords(f.origin + 10 * f.up)
        assert abs(s) < 1e-9 and abs(th) < 1e-9 and r == pytest.approx(10)
        assert f.coords(f.origin + 10 * f.fw)[1] == pytest.approx(90)


def test_lift_profile():
    lift = gp.lift_profile
    end, edge, row = gp.PAD_END, gp.PAD_EDGE, gp.ROW_EDGE
    assert lift(0.0, 0.0) == pytest.approx(gp.LIFT_TOP)
    assert lift(0.0, (row + edge) / 2) == pytest.approx(gp.LIFT_SIDE)
    assert lift(0.0, -(row + edge) / 2) == pytest.approx(gp.LIFT_SIDE)
    assert lift(end + gp.RAMP_END, 0.0) == 0 and lift(0.0, edge + gp.RAMP_EDGE) == 0
    # ступеньки «ткань -> боковой ряд -> средний ряд» по 0,5–1 см
    assert 0.5 <= gp.LIFT_SIDE <= 1.0 and 0.5 <= gp.LIFT_TOP - gp.LIFT_SIDE <= 1.0
    # переход по середине шага сетки: на самой границе — половина ступеньки
    assert lift(end, 0.0) == pytest.approx(gp.LIFT_TOP / 2)
    assert lift(0.0, row) == pytest.approx((gp.LIFT_TOP + gp.LIFT_SIDE) / 2)


# --- геометрия --------------------------------------------------------------------------------------------------

def test_package_ok(built):
    changed = gl.assert_package_ok(built, gl.ORIG)
    assert changed == {gl.BODY, DIFF, NORM, PMSK}      # шляпа не меняется


def test_only_shoulder_vertices_move(orig, edit, pads):
    v = _moved(orig, edit)
    mine = np.concatenate([pads.verts['Left'], pads.verts['Right']])
    assert np.isin(v, mine).all()
    assert np.array_equal(np.sort(v), np.sort(pads.moved))
    for side in ('Left', 'Right'):
        k = np.isin(v, pads.verts[side]).sum()
        assert 70 <= k <= 200, (side, k)
    d = (edit.P[v] - orig.P[v]).astype('f8')
    ln = np.linalg.norm(d, axis=1)
    assert ln.min() >= 0.3 - 1e-4 and ln.max() <= 2.0 + 1e-4
    n0 = unpack_normals(orig.T[v]).astype('f8')
    assert (np.sum(d * n0, axis=1) / ln > 0.8).all()        # наружу, вдоль родной нормали
    # левая сторона — зеркало правой
    side = np.sign(orig.P[v, 1])
    key = lambda s: np.sort(np.round(np.c_[orig.P[v][side == s] * [1, s, 1], ln[side == s]], 2), axis=0)
    assert np.allclose(key(1), key(-1), atol=0.02)


def test_rest_of_mesh_unchanged(orig, edit, pads):
    for k in ('SK', 'UV', 'PM', 'tris', 'adj'):
        assert np.array_equal(getattr(edit, k), getattr(orig, k)), k
    mine = np.concatenate([pads.verts['Left'], pads.verts['Right']])
    rest = np.setdiff1d(np.arange(len(orig.P)), mine)
    assert np.array_equal(edit.P[rest], orig.P[rest])
    assert np.array_equal(edit.T[rest], orig.T[rest])


def test_coincident_vertices_stay_together(orig, edit):
    g = gl._position_groups(orig.P)
    lo = np.full((g.max() + 1, 3), np.inf)
    hi = np.full((g.max() + 1, 3), -np.inf)
    np.minimum.at(lo, g, edit.P)
    np.maximum.at(hi, g, edit.P)
    assert (hi - lo).max() < 1e-3


def test_welded_and_collar_not_moved(orig, edit, pads):
    assert len(pads.pinned) == 6                            # по три вершины у ворота на сторону
    assert np.array_equal(edit.P[pads.pinned], orig.P[pads.pinned])


def test_rows_step_outward(orig, edit, pads):
    v = pads.moved
    lift = np.linalg.norm((edit.P[v] - orig.P[v]).astype('f8'), axis=1)
    for side in ('Left', 'Right'):
        f = pads.frames[side]
        sel = np.isin(v, pads.verts[side])
        s, th, _ = f.coords(orig.P[v[sel]])
        far = gp.collar_distance(orig, orig.P[v[sel]]) > gp.PIN_NEAR + gp.PIN_FADE
        inner = s < gp.PAD_END - gp.RAMP_END
        top = far & inner & (np.abs(th) < gp.ROW_EDGE - gp.RAMP_EDGE / 2)
        mid = far & inner & (np.abs(th) > gp.ROW_EDGE + gp.RAMP_EDGE / 2) & (np.abs(th) < gp.PAD_EDGE - gp.RAMP_EDGE / 2)
        assert top.sum() > 10 and mid.sum() > 10
        assert np.allclose(lift[sel][top], gp.LIFT_TOP, atol=0.02)
        assert np.allclose(lift[sel][mid], gp.LIFT_SIDE, atol=0.02)


def test_pad_extent(orig, pads):
    for side in ('Left', 'Right'):
        vv = pads.verts[side]
        s, th, _ = pads.frames[side].coords(orig.P[vv])
        out = (s > gp.PAD_END + gp.RAMP_END / 2) | (np.abs(th) > gp.PAD_EDGE + gp.RAMP_EDGE / 2)
        assert not np.isin(vv[out], pads.moved).any()
        # до середины плеча-руки (кость ArmRoll_helper) наплечник доходит, ниже — нет
        assert gp.PAD_END > np.linalg.norm(pads.frames[side].origin - gp._bone(orig, f'{side}ArmRoll_helper'))
        assert gp.PAD_END < np.linalg.norm(pads.frames[side].origin - gp._bone(orig, f'{side}ForeArm')) * 0.6


def test_moved_normals_outward_and_tangents(orig, edit, pads):
    v = np.unique(np.concatenate([pads.moved, pads.reframed]))
    assert np.isin(pads.reframed, np.concatenate([pads.verts['Left'], pads.verts['Right']])).all()
    n = unpack_normals(edit.T[v]).astype('f8')
    n0 = unpack_normals(orig.T[v]).astype('f8')
    assert (np.sum(n * n0, axis=1) > 0.6).all()
    ref = tangent_frames(edit.P, edit.UV[:, :2], edit.tris[gl.section_rows(edit, 0)], n_all := unpack_normals(edit.T))
    assert np.abs(ref[v, :3].astype(int) - edit.T[v, :3].astype(int)).max() <= 2
    assert (ref[v, 7] == edit.T[v, 7]).mean() > 0.97
    assert np.array_equal(edit.T[v, 3], orig.T[v, 3])
    t = (edit.T[v, :3].astype('f8') - 127.5) / 127.5
    assert np.abs(np.sum(t * n_all[v], axis=1)).max() < 0.05
    # швы развёртки: у вершин одной точки с общей нормалью в оригинале нормаль остаётся общей
    g = gl._position_groups(orig.P[v])
    for k in np.unique(g):
        same = v[g == k]
        if len(same) > 1 and np.ptp(orig.T[same, 4:7].astype(int), axis=0).max() == 0:
            assert np.ptp(edit.T[same, 4:7].astype(int), axis=0).max() <= 1


# --- атлас и краска ---------------------------------------------------------------------------------------------

def test_sleeve_texels_shared_torso_not(orig, pads):
    fl = gp.field(orig, pads, 2048, sides=('Left',))
    fr = gp.field(orig, pads, 2048, sides=('Right',))
    ml = np.zeros((2048, 2048), bool)
    mr = np.zeros_like(ml)
    ml[fl.ys, fl.xs] = True
    mr[fr.ys, fr.xs] = True
    both = ml & mr
    assert both.sum() > 50000                                  # рукав — общий участок атласа
    assert (ml & ~mr).sum() > 20000 and (mr & ~ml).sum() > 20000   # грудь и спина у плеч — свои у каждой стороны


def test_both_sides_want_same_paint(orig, pads, tex0):
    # на общем участке рукава краска, посчитанная по левой руке, совпадает с краской по правой: кладётся один раз
    straw = gp.straw_color(Image.fromarray(tex0[DIFF].astype('u1')), gl.Edit.load(gl.ORIG, gl.HAT))
    out = {}
    for side in ('Left', 'Right'):
        f = gp.field(orig, pads, 2048, sides=(side,))
        rgba, _ = gp.diff_values(f, tex0[DIFF].astype('f8'), straw)
        img = np.full((2048, 2048, 4), np.nan)
        img[f.ys, f.xs] = rgba
        out[side] = img
    both = ~np.isnan(out['Left'][..., 0]) & ~np.isnan(out['Right'][..., 0])
    diff = np.abs(out['Left'][both] - out['Right'][both])
    assert both.sum() > 50000
    assert np.percentile(diff, 99.5) <= 3


def test_texels_not_shared_with_others(orig, pads, mask):
    mine = np.concatenate([pads.rows['Left'], pads.rows['Right']])
    atlas = np.concatenate([gl.section_rows(orig, i) for i in gp.ATLAS_SECTIONS])
    others = np.setdiff1d(atlas, mine)
    m = gl.texel_mask(orig.UV[:, :2], orig.tris[others], 2048)
    hat = gl.Edit.load(gl.ORIG, gl.HAT)
    m |= gl.texel_mask(hat.UV[:, :2], hat.tris, 2048)
    assert mask.sum() > 50000
    assert not (mask & _erode(m)).any()


def test_only_mask_texels_change(tex0, tex1, mask, heel):
    p = (tex0[PMSK] != tex1[PMSK]).any(-1)
    assert (p & mask).sum() > 50000
    assert not (p & ~_blocks(mask | heel)).any()
    d = (tex0[DIFF] != tex1[DIFF]).any(-1)
    assert (d & mask).sum() > 50000
    assert not (d & ~_blocks(mask)).any()
    n = (tex0[NORM] != tex1[NORM]).any(-1)
    m4 = np.repeat(np.repeat(mask, 2, 0), 2, 1)
    assert (n & m4).sum() > 100000
    assert not (n & ~_blocks(m4)).any()


def _blocks_changed(a, b, mip):
    x = np.frombuffer(a.data, 'u1')[mip.offset:mip.offset + mip.size].reshape(-1, 16)
    y = np.frombuffer(b.data, 'u1')[mip.offset:mip.offset + mip.size].reshape(-1, 16)
    return (x != y).any(1).reshape(max(mip.height // 4, 1), max(mip.width // 4, 1))


def _pool(m, f):
    h, w = m.shape
    return m.reshape(h // f, f, w // f, f).any((1, 3))


def test_bc7_blocks_change_only_under_mask(built, mask, heel):
    a, b = Package.load(gl.ORIG), Package.load(built)
    for name, scale in ((DIFF, 1), (NORM, 2), (PMSK, 1)):
        t = mkx_texture.read_texture(a, name)
        m = np.repeat(np.repeat(mask | heel if name == PMSK else mask, scale, 0), scale, 1)
        for k, mip in enumerate(t.mips):
            if mip.width < 4:
                break
            ok = _pool(m, t.mips[0].width // mip.width * 4)
            changed = _blocks_changed(a, b, mip)
            assert not (changed & ~ok).any(), (name, k)
            if k < 4:
                assert changed.sum() > 10, (name, k)


def _lum(px):
    return px[..., :3] @ np.array([0.30, 0.59, 0.11])


def test_pad_is_dark_navy(tex1, f2048):
    plate = f2048.e > gp.TRIM_W + 0.3
    px = tex1[DIFF][f2048.ys[plate], f2048.xs[plate]]
    assert len(px) > 30000
    med = np.median(px[:, :3], 0)
    assert np.abs(med - gp.NAVY).max() <= 10, med
    assert med[2] > med[0] + 15
    assert _lum(px).mean() < 70


def test_trim_is_straw_like_hat(tex0, tex1, f2048):
    straw = gp.straw_color(Image.fromarray(tex0[DIFF].astype('u1')), gl.Edit.load(gl.ORIG, gl.HAT))
    assert straw[0] > straw[2] + 15                        # солома тёплая
    trim = (f2048.e > 0.2 * gp.TRIM_W) & (f2048.e < 0.8 * gp.TRIM_W)
    px = tex1[DIFF][f2048.ys[trim], f2048.xs[trim], :3]
    assert len(px) > 3000
    assert px[:, 0].mean() > px[:, 2].mean() + 15
    assert _lum(px).mean() > 1.5 * _lum(np.array(gp.NAVY, 'f8'))


def test_stitches_cross_row_edges(tex1, f2048):
    # светлые стежки поперёк границ рядов: у границы ряда есть и светлые точки, и тёмный шов
    near = (np.abs(f2048.g) < 0.3) & (f2048.e > gp.TRIM_W + 0.5)
    lum = _lum(tex1[DIFF][f2048.ys[near], f2048.xs[near]].astype('f8'))
    assert (lum > 90).sum() > 300
    assert (lum < 30).sum() > 300


def test_shadow_under_edges(tex0, tex1, f2048, mask):
    band = (f2048.e < -0.2) & (f2048.e > -0.6 * gp.SHADOW_W)
    old, new = tex0[DIFF][f2048.ys[band], f2048.xs[band]], tex1[DIFF][f2048.ys[band], f2048.xs[band]]
    assert len(old) > 3000
    assert _lum(new).mean() < 0.8 * _lum(old).mean()
    far = (f2048.e < -1.05 * gp.SHADOW_W) & ~_blocks(mask)[f2048.ys, f2048.xs]
    assert far.sum() > 10000
    assert np.array_equal(tex0[DIFF][f2048.ys[far], f2048.xs[far]], tex1[DIFF][f2048.ys[far], f2048.xs[far]])


def test_norm_plate_smooth_features_sharp(orig, pads, tex0, tex1):
    f = gp.field(orig, pads, 4096)
    nxy = lambda a: (a[f.ys, f.xs, :2] - 127.5) / 127.5
    old, new = nxy(tex0[NORM]), nxy(tex1[NORM])
    plate = (f.e > gp.TRIM_W + 0.4) & (np.abs(f.g) > 0.6) & (f.stitch > 0.3)
    assert plate.sum() > 50000
    # складки ткани под пластиной пропадают
    assert new[plate].std(0).mean() < 0.6 * old[plate].std(0).mean()
    # у края ряда и у канта нормаль заметно наклонена
    edge = (np.abs(f.g) < 0.12) & (f.e > gp.TRIM_W + 0.4)
    assert np.percentile(np.linalg.norm(new[edge], axis=1), 75) > 0.25
    assert (tex1[NORM][f.ys, f.xs, 2] > 127).all()               # нормаль смотрит наружу
    # A в Norm не рисуется: в оригинале 254–255, после перекодирования блока сдвиг на единицу-две
    assert np.abs(tex1[NORM][..., 3] - tex0[NORM][..., 3]).max() <= 2


def test_pmsk_primary_layer(tex0, tex1, f2048, mask, heel):
    """Проба слоя: внутри наплечника Pmsk.B = 0 (у кимоно 255), на рукаве и в тени под краем — как было; остальные
    каналы — те же с точностью до шума перекодирования блоков BC7."""
    c = gp.LAYER_CHANNEL
    assert c == 2
    plate = f2048.e > 0.5
    assert plate.sum() > 50000
    assert (tex0[PMSK][f2048.ys[plate], f2048.xs[plate], c] > 240).all()
    assert (tex1[PMSK][f2048.ys[plate], f2048.xs[plate], c] <= 2).all()
    sleeve = f2048.e < -0.3
    assert sleeve.sum() > 50000
    old, new = tex0[PMSK][f2048.ys[sleeve], f2048.xs[sleeve]], tex1[PMSK][f2048.ys[sleeve], f2048.xs[sleeve]]
    assert np.abs(old - new).max() <= 2
    other = [k for k in range(4) if k != c]
    assert np.abs(tex1[PMSK][..., other] - tex0[PMSK][..., other]).max() <= 4
    # вне маски вещи и шва на пятках канал не трогается (кроме шума в блоках BC7, которые они задевают)
    assert not ((tex1[PMSK][..., c] != tex0[PMSK][..., c]) & ~_blocks(mask | heel)).any()


def test_heel_seam_found_by_data(orig, pads, heel):
    """Не на слое кимоно в секции кимоно (вне наплечников) только шов сзади на пятках: 60 треугольников, по 30 на
    ногу, обе ноги в одних точках атласа (x 1071–1113, y 1339–1478), B = 126; остров отдельный, чужих точек в нём
    нет."""
    pm = gl.read_textures(gl.ORIG, [PMSK])[PMSK]
    rows = gp.heel_rows(orig, pads, pm)
    assert len(rows) == gp.HEEL_TRIANGLES == 60
    assert np.isin(rows, gl.section_rows(orig, gp.SECTION)).all()
    assert [len(p) for p in gl.components(orig, rows)] == [30, 30]
    P = orig.P[np.unique(orig.tris[rows])]
    assert (P[:, 0] < -13).all() and (P[:, 2] < 12).all()          # сзади, у пола
    seam = gl.texel_mask(orig.UV[:, :2], orig.tris[rows], 2048)
    ys, xs = np.nonzero(seam)
    assert seam.sum() == 6020 and (xs.min(), xs.max(), ys.min(), ys.max()) == (1071, 1113, 1339, 1478)
    b = np.asarray(pm)[..., gp.LAYER_CHANNEL]
    assert (b[seam] == 126).all()
    assert heel.sum() > seam.sum() and (heel & seam).sum() == seam.sum()


def test_heel_seam_on_kimono_layer(tex0, tex1, orig, mask, heel):
    """Под швом на пятках B = 255 (слой кимоно), R, G, A — как были; в точках секции кимоно вне наплечников и шва B
    не изменился."""
    c = gp.LAYER_CHANNEL
    assert (tex0[PMSK][heel, c] == 126).all()
    assert (tex1[PMSK][heel, c] >= 253).all()
    other = [k for k in range(4) if k != c]
    assert np.abs(tex1[PMSK][heel][:, other] - tex0[PMSK][heel][:, other]).max() <= 2
    s0 = gl.texel_mask(orig.UV[:, :2], orig.tris[gl.section_rows(orig, gp.SECTION)], 2048)
    rest = s0 & ~_blocks(mask | heel)
    assert rest.sum() > 500000
    assert np.array_equal(tex1[PMSK][rest, c], tex0[PMSK][rest, c])


def test_mask_saved(mask, tex0, tex1):
    assert mask.shape == (2048, 2048)
    d = (tex0[DIFF] != tex1[DIFF]).any(-1)
    assert (d & mask).sum() > 0.9 * mask.sum()


# --- проверки 1 и 2 плана: поверх чужих вещей и поверх палитры ---------------------------------------------------

def _other_items(src, dst):
    """Пакет, как будто в нём уже лежат чужие вещи: сдвинуты вершины обмоток (секция 1), перекрашен участок
    обмоток в Diff и Pmsk. Плеч и их точек атласа не касается."""
    pkg = Package.load(src)
    e = gl.Edit.load(pkg, gl.BODY)
    v1 = gl.section_verts(e, 1)[:200]
    e.P[v1] += np.array([0.5, 0, 0], 'f4')
    e.write()
    img = gl.read_textures(pkg, [DIFF, PMSK])
    out = {}
    for n, im in img.items():
        a = np.asarray(im).copy()
        a[1700:1760, 1200:1260, :3] = (200, 30, 30)
        out[n] = Image.fromarray(a)
    gl.write_textures(pkg, out)
    return gl.save_package(pkg, dst)


@pytest.fixture(scope='module')
def layered(tmp_path_factory, built):
    d = tmp_path_factory.mktemp('pads-layered')
    first = _other_items(gl.ORIG, str(d / 'other' / gl.CHAR))
    over = gp.build(str(d / 'over' / gl.CHAR), first)
    under = _other_items(built, str(d / 'under' / gl.CHAR))
    return first, over, under


def test_over_other_items_any_order(layered, built):
    # «чужое, потом наплечники» = «наплечники, потом чужое»: меш байт в байт, текстуры — точка в точку на всех
    # уровнях, кроме двух самых мелких (8 и 4 точки): там блок BC7 общий у обеих вещей, и вторая запись
    # усредняет уже сжатую краску первой (write_blocks, сжатие с потерями)
    first, over, under = layered
    gl.assert_package_ok(over, first)
    a, b = Package.load(over), Package.load(under)
    assert gl.changed_exports(a, b) <= {DIFF, NORM, PMSK}
    for name in gl.TEXTURES:
        for mip in mkx_texture.read_texture(a, name).mips:
            x = np.asarray(mkx_texture.decode_mip(a, mip).convert('RGBA')).astype(int)
            y = np.asarray(mkx_texture.decode_mip(b, mip).convert('RGBA')).astype(int)
            if mip.width >= 16:
                assert np.array_equal(x, y), (name, mip.width)
            else:
                # в Pmsk наплечники роняют B на 255 у ~117 тыс. точек, а чужая вещь здесь красит Pmsk резко (200, 30,
                # 30): общий блок уровня 8 сжимается в другом порядке с разницей до 11. Настоящие вещи Pmsk не пишут
                assert np.abs(x - y).max() <= (16 if name == PMSK else 8), (name, mip.width)


def test_rebuild_on_built_raises(built, tmp_path):
    with pytest.raises(ValueError, match='плеч'):
        gp.build(str(tmp_path / gl.CHAR), built)


@pytest.fixture(scope='module')
def recolored(tmp_path_factory):
    d = tmp_path_factory.mktemp('pads-recolored')
    base = gl.recolored_base(str(d / 'base' / gl.CHAR))
    return base, gp.build(str(d / 'pkg' / gl.CHAR), base)


def test_on_recolored_base(recolored, built, edit, f2048):
    base, path = recolored
    gl.assert_package_ok(path, base)
    e = gl.Edit.load(path, gl.BODY)
    assert np.array_equal(e.P, edit.P) and np.array_equal(e.T, edit.T)
    a = np.asarray(gl.read_textures(path, [DIFF])[DIFF]).astype(int)
    b = np.asarray(gl.read_textures(built, [DIFF])[DIFF]).astype(int)
    # кожа — своя краска, от основы не зависит; стежки (солома основы) и их блоки BC7 не считаются
    plate = (f2048.e > gp.TRIM_W + 0.3) & (f2048.stitch > gp.STITCH_W / 2 + 0.6)
    pa, pb = a[f2048.ys[plate], f2048.xs[plate]], b[f2048.ys[plate], f2048.xs[plate]]
    assert plate.sum() > 50000
    d = np.abs(pa - pb).max(1)
    assert np.percentile(d, 99.9) <= 2 and d.max() <= 6       # остаток — шум сжатия у блоков с кантом
    trim = (f2048.e > 0.2 * gp.TRIM_W) & (f2048.e < 0.8 * gp.TRIM_W)
    ta, tb = a[f2048.ys[trim], f2048.xs[trim], :3].mean(0), b[f2048.ys[trim], f2048.xs[trim], :3].mean(0)
    assert np.abs(ta - tb).max() > 8                       # кант — солома со шляпы основы, у палитры он другой
