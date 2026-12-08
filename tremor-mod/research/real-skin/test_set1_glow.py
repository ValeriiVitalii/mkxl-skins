import colorsys
import os
import struct

import numpy as np
import pytest

import druza_skins
import mkx_material as mm
import mkx_texture
import set1_glow as sg
from druza_mesh import _orig, _rows, raster
from druza_paint import CRYSTAL_RGB
from druza_testlib import load_original
from mkx_package import Package
from mkx_skelmesh import read_mesh, read_streams
from slots import MeshEdit

PALETTE_ID = 'tremor-blood-crystal-set1'
TEXTURES = ('Tremor_A1_Pmsk', 'Tremor_A1_Diff')
ALLOWED = {(n, 'Texture2D') for n in TEXTURES} | {(n, 'MaterialInstanceConstant') for n in sg.METAL_MICS}
IMPORT_SIZE = 44


def _palette_path():
    v = next(v for v in druza_skins.variants() if v.id == PALETTE_ID)
    path = os.path.join(druza_skins.BUILD, v.id, 'belt', druza_skins.CHAR)
    if not os.path.exists(path):
        pytest.skip(f'нет собранной расцветки {path}')
    return v, path


@pytest.fixture(scope='module')
def rect():
    return sg.crystal_rect()


@pytest.fixture(scope='module')
def base():
    return Package.load(sg.BASE)


@pytest.fixture(scope='module')
def edit(base):
    return MeshEdit.load(base)


@pytest.fixture(scope='module')
def weight(edit, rect):
    return sg.glow_weight(edit, rect, 2048)


@pytest.fixture(scope='module')
def crystal(edit, rect):
    return sg.crystal_mask(edit, rect, 2048)


@pytest.fixture(scope='module')
def built_path(tmp_path_factory):
    return sg.build(str(tmp_path_factory.mktemp('glow') / 'CHAR_Tremor_A.xxx'), sg.BASE)


@pytest.fixture(scope='module')
def built(built_path):
    return Package.load(built_path)


@pytest.fixture(scope='module')
def built_b(tmp_path_factory):
    return Package.load(sg.build_b(str(tmp_path_factory.mktemp('glow-b') / 'CHAR_Tremor_A.xxx'), sg.BASE))


@pytest.fixture(scope='module')
def palette(tmp_path_factory):
    v, path = _palette_path()
    out = sg.build(str(tmp_path_factory.mktemp('glow-palette') / 'CHAR_Tremor_A.xxx'), path)
    return v, Package.load(path), Package.load(out)


def _decoded(pkg, name, level=0):
    t = mkx_texture.read_texture(pkg, name)
    return np.asarray(mkx_texture.decode_mip(pkg, t.mips[level]).convert('RGBA'), int)


def _pool(mask, f):
    h, w = mask.shape
    return mask.reshape(h // f, f, w // f, f).any((1, 3))


def _live(edit, sections):
    tris, uv = _orig(edit)
    rows = _rows(edit, sections)
    rows = rows[np.ptp(tris[rows], axis=1) > 0]
    return raster(uv[tris[rows]], 2048)


def _metal_not_crystal(edit, crystal):
    """Точки, которые читает металл (секция 0) не под кристаллами, и точки других секций атласа. Треугольники
    кристаллов растеризуются на точку за край прямоугольника — эти точки свои, их не считаем."""
    tris, uv = _orig(edit)
    own = raster(uv[tris[sg.crystal_rows(edit, sg.crystal_rect())]], 2048)
    return _live(edit, (0,)) & ~crystal & ~own, _live(edit, (1, 2, 3, 6, 7))


def _px(rect):
    return [int(round(c * 2048)) for c in rect]


def _srgb_to_linear(c):
    c = np.asarray(c, 'f8') / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _hue(rgb):
    return colorsys.rgb_to_hsv(*(np.asarray(rgb[:3], 'f8') / max(rgb[:3])))[0]


# --- маска кристаллов ----------------------------------------------------------------------------------------------

def test_crystal_rect_is_the_druza_one(rect):
    # прямоугольник кристаллов «Друзы» (druza_mesh.free_rects по оригиналу): 235×45 под плитой
    x0, y0, x1, y1 = _px(rect)
    assert (x1 - x0, y1 - y0) == (235, 45)


def test_crystal_points_only_in_rect_and_under_crystals(edit, rect, crystal):
    x0, y0, x1, y1 = _px(rect)
    inside = np.zeros_like(crystal)
    inside[y0:y1, x0:x1] = True
    assert crystal.sum() > 0.8 * (x1 - x0) * (y1 - y0)
    assert not (crystal & ~inside).any()
    metal_rest, others = _metal_not_crystal(edit, crystal)
    assert not (crystal & others).any()
    tris, uv = _orig(edit)
    rows = sg.crystal_rows(edit, rect)
    assert len(rows) == 240                     # 8 шипов на плечо, у каждого 4–6 граней по 2 треугольника + острия
    assert not (crystal & ~raster(uv[tris[rows]], 2048)).any()


def test_weight_only_on_crystal_points(weight, crystal):
    assert weight.shape == (2048, 2048)
    assert weight.min() >= 0 and weight.max() <= 1
    assert not ((weight > 0) & ~crystal).any()
    assert (weight > 0).sum() > 0.6 * crystal.sum()


def test_weight_zero_on_slab_stone(weight, edit):
    orig = MeshEdit.load(load_original())
    from druza_mesh import free_rects
    from slots import find_slot
    slab, _ = free_rects(orig, find_slot(orig, 1))
    x0, y0, x1, y1 = _px(slab)
    assert not weight[y0 - 8:y1, x0 - 8:x1 + 8].any()


def test_core_brighter_than_edges(weight, rect):
    x0, y0, x1, y1 = _px(rect)
    w = weight[y0:y1, x0:x1]
    h = y1 - y0
    core = w[int(h * 0.45):int(h * 0.85), 12:-12]
    rim = np.concatenate([w[:, :3].ravel(), w[:, -3:].ravel(), w[:3].ravel()])
    assert core.mean() > 0.6 and core.max() == pytest.approx(1.0, abs=0.02)
    assert rim.max() < 0.3 and core.mean() > 3 * rim.mean()


def test_weight_fades_into_slab_side(weight, rect):
    # нижняя часть шипа утоплена в плиту: со стороны плиты вес гаснет, чтобы мелкие уровни не светили на плиту
    x0, y0, x1, y1 = _px(rect)
    assert not weight[y0:y0 + 5, x0:x1].any()


def test_crystal_color_from_base_diff(base, rect):
    rgb = sg.crystal_color(_decoded(base, 'Tremor_A1_Diff'), rect)
    assert np.abs(np.asarray(rgb) - CRYSTAL_RGB).max() < 6


def test_glow_color_keeps_crystal_hue():
    c = sg.glow_color(CRYSTAL_RGB)
    assert len(c) == 4 and c[3] == 1.0
    assert max(c[:3]) == pytest.approx(1.0)
    lin = _srgb_to_linear(CRYSTAL_RGB)
    assert np.allclose(np.asarray(c[:3]), lin / lin.max(), atol=1e-6)


def test_parent_defaults_match_startup():
    import glow_probe
    if not os.path.exists(glow_probe.STARTUP):
        pytest.skip('нет Startup.xxx')
    startup = Package.load(glow_probe.STARTUP)
    objs = glow_probe.Objects(startup)
    for parent, defaults in sg.PARENT_DEFAULTS.items():
        info = glow_probe.base_material(startup, objs, parent.replace('_MIC', ''))
        assert info['mic_own'] == {}
        scalars = dict(s for s in info['scalars'] if isinstance(s, tuple))
        for k, v in defaults.items():
            assert scalars[k] == pytest.approx(v, abs=1e-3), (parent, k)
        assert 'GLOW_Color' in dict(v for v in info['vectors'] if isinstance(v, tuple))
        assert info['emissive']
    metal_glow = objs.index(glow_probe.LIB + 'CHAR_MetalGlow_MIC')
    assert objs.export_guid(metal_glow) == sg.METAL_GLOW_GUID


# --- сборка: путь 1 (импорт CHAR_Metal_MIC -> CHAR_MetalGlow_MIC) ------------------------------------------------

def test_file_size(built_path):
    assert os.path.getsize(built_path) == os.path.getsize(sg.BASE) == 57606144


def test_mesh_untouched(base, built):
    e = next(x for x in base.exports if (x.name, x.class_name) == ('Tremor_A', 'SkeletalMesh'))
    assert bytes(base.data[e.offset:e.offset + e.size]) == bytes(built.data[e.offset:e.offset + e.size])
    m0, m1 = read_mesh(base, 'Tremor_A'), read_mesh(built, 'Tremor_A')
    assert read_streams(built, m1)['count'] == 23362
    assert [(s.material, s.base_index, s.triangles) for s in m0.sections] == [(s.material, s.base_index, s.triangles) for s in m1.sections]


def _changed_outside(base, built, allowed_ranges):
    assert len(base.data) == len(built.data)
    assert [(e.name, e.offset, e.size) for e in base.exports] == [(e.name, e.offset, e.size) for e in built.exports]
    keep = np.ones(len(base.data), bool)
    for e in base.exports:
        if (e.name, e.class_name) in ALLOWED:
            keep[e.offset:e.offset + e.size] = False
    for at, size in allowed_ranges:
        keep[at:at + size] = False
    a, b = np.frombuffer(base.data, 'u1'), np.frombuffer(built.data, 'u1')
    return np.nonzero(keep & (a != b))[0]


def _import_entry(pkg, index):
    at = struct.unpack_from('<Q', pkg.data, 0x51)[0] + (-index - 1) * IMPORT_SIZE
    return at, struct.unpack_from('<11i', pkg.data, at)


def test_only_allowed_objects_change(base, built):
    # кроме двух текстур и двух MIC металла меняется только запись импорта CHAR_Metal_MIC
    at, _ = _import_entry(base, sg.METAL_IMPORT)
    assert len(_changed_outside(base, built, [(at, IMPORT_SIZE)])) == 0
    assert len(_changed_outside(base, built, [])) > 0


def test_metal_import_points_to_metal_glow(base, built):
    at, old = _import_entry(base, sg.METAL_IMPORT)
    _, new = _import_entry(built, sg.METAL_IMPORT)
    assert base.names[old[5]] == 'CHAR_Metal_MIC'
    assert built.names[new[5]] == 'CHAR_MetalGlow_MIC' and new[6] == 0
    assert new[:5] == old[:5]                    # класс и внешний пакет те же: BaseMaterials
    assert struct.pack('<4i', *new[7:11]) == sg.METAL_GLOW_GUID
    for mic in sg.METAL_MICS:
        assert mm.get_object_refs(built, mic, 'Parent') == [sg.METAL_IMPORT]


def _effective(pkg, mic, parent):
    s = dict(sg.PARENT_DEFAULTS[parent])
    s.update(mm.scalar_params(pkg, mic))
    return s


def _check_mics(base, built, parent, rgb):
    for mic in sg.METAL_MICS:
        old_s, new_s = mm.scalar_params(base, mic), mm.scalar_params(built, mic)
        assert new_s['GLOW_MaxBright'] == pytest.approx(sg.GLOW_MAX_BRIGHT)
        eff = _effective(built, mic, parent)
        for k, v in old_s.items():
            assert eff[k] == pytest.approx(v, abs=1e-6), (mic, k)          # снятые параметры равны умолчанию родителя
        vec = mm.vector_params(built, mic)
        assert vec['GLOW_Color'] == pytest.approx(sg.glow_color(rgb), abs=1e-5)
        try:
            old_v = mm.vector_params(base, mic)
        except KeyError:
            old_v = {}
        assert {k: v for k, v in vec.items() if k != 'GLOW_Color'} == old_v
        tex = lambda p: {k: struct.unpack_from('<i', p.data, at)[0] for k, at in mm._param_slots(p, mic, 'TextureParameterValues').items()}
        assert tex(built) == tex(base)
        assert set(mm.get_object_refs(built, mic, 'ReferencedTextures')) == set(mm.get_object_refs(base, mic, 'ReferencedTextures'))


def test_metal_mics_get_glow_params(base, built):
    _check_mics(base, built, 'CHAR_MetalGlow_MIC', sg.crystal_color(_decoded(base, 'Tremor_A1_Diff'), sg.crystal_rect()))


def test_texture_blocks_change_only_at_crystals(base, built, crystal, edit):
    metal_rest, others = _metal_not_crystal(edit, crystal)
    g0 = _decoded(base, 'Tremor_A1_Pmsk')[..., 1]
    stray = metal_rest & ~others & (g0 >= sg.G_ON)
    for name, allowed in (('Tremor_A1_Pmsk', crystal | stray), ('Tremor_A1_Diff', crystal)):
        t = mkx_texture.read_texture(base, name)
        for k, mip in enumerate(t.mips):
            if mip.width < 4:
                break
            a = np.frombuffer(base.data, 'u1')[mip.offset:mip.offset + mip.size].reshape(-1, 16)
            b = np.frombuffer(built.data, 'u1')[mip.offset:mip.offset + mip.size].reshape(-1, 16)
            changed = (a != b).any(1).reshape(mip.height // 4, mip.width // 4)
            assert not (changed & ~_pool(allowed, 2048 // mip.width * 4)).any(), (name, k)
            if k < 4:
                assert changed.sum() > 10, (name, k)


def test_pmsk_g_is_the_glow_weight(built, weight):
    g = _decoded(built, 'Tremor_A1_Pmsk')[..., 1]
    on = weight > 0
    assert np.abs(g[on] - np.round(255 * weight[on])).mean() < 3
    assert np.median(g[weight > 0.9]) > 225


def test_other_pmsk_channels_and_diff_rgb_kept(base, built, crystal):
    p0, p1 = _decoded(base, 'Tremor_A1_Pmsk'), _decoded(built, 'Tremor_A1_Pmsk')
    for ch in (0, 2, 3):
        # R, B, A шейдер читает; блоки BC7 перекодированы целиком, у A (слой материала) ошибка заметнее всего:
        # на основе 1,6% точек кристаллов уходят больше чем на 8 из 255, единичные — до 45
        d = np.abs(p0[..., ch] - p1[..., ch])[crystal]
        assert d.mean() < 2 and np.percentile(d, 99) <= 16 and (d > 8).mean() < 0.03, ch
    d0, d1 = _decoded(base, 'Tremor_A1_Diff'), _decoded(built, 'Tremor_A1_Diff')
    a = d1[..., 3][crystal]                      # затенение с кристаллов снято: свечение не гаснет в «AO»
    assert np.percentile(a, 1) >= 250 and a.min() >= 220
    d = np.abs(d0[..., :3] - d1[..., :3])[crystal]
    assert d.mean() < 2 and np.percentile(d, 99) <= 16


def _bilinear(img, ys, xs, f):
    """Значение уровня с шагом f (билинейно) в центрах точек атласа 2048 — так его прочтёт шейдер."""
    n = img.shape[0]
    fy, fx = (ys + 0.5) / f - 0.5, (xs + 0.5) / f - 0.5
    y0, x0 = np.floor(fy).astype(int), np.floor(fx).astype(int)
    ty, tx = fy - y0, fx - x0
    at = lambda y, x: img[np.clip(y, 0, n - 1), np.clip(x, 0, n - 1)]
    return (at(y0, x0) * (1 - tx) * (1 - ty) + at(y0, x0 + 1) * tx * (1 - ty)
            + at(y0 + 1, x0) * (1 - tx) * ty + at(y0 + 1, x0 + 1) * tx * ty)


def test_no_new_glow_where_metal_reads_outside_crystals(base, built, crystal, edit, rect):
    # металл вне кристаллов на уровнях 0–3 не читает Pmsk.G выше порога там, где раньше не читал. С уровня 4
    # (тексель 16 точек) нижний край плиты делит тексели с кристаллами и слабо светится: только полоса плиты
    # над кристаллами и не ярче трети ядра — это в отчёте
    metal_rest, _ = _metal_not_crystal(edit, crystal)
    ys, xs = np.nonzero(metal_rest)
    x0, y0, x1, y1 = _px(rect)
    for level in range(7):
        f = 2 ** level
        g0 = _bilinear(_decoded(base, 'Tremor_A1_Pmsk', level)[..., 1].astype('f8'), ys, xs, f)
        g1 = _bilinear(_decoded(built, 'Tremor_A1_Pmsk', level)[..., 1].astype('f8'), ys, xs, f)
        new = (g1 >= sg.G_ON) & (g0 < sg.G_ON)
        if level < 4:
            assert not new.any(), (level, int(new.sum()), g1[new].max())
        else:
            band = (ys >= y0 - f) & (ys < y0) & (xs >= x0 - 1) & (xs <= x1)    # растр плиты выходит на точку за край
            assert not (new & ~band).any(), level
            assert g1[new].max() < 255 / 3, level


def test_emissive_texture_reads_built_package(built, crystal):
    em = sg.emissive_texture(built)
    lit = em.max(-1) > 0
    assert lit.sum() > 0.5 * crystal.sum()
    assert not (lit & ~crystal).any()
    peak = em[lit].max(0)
    assert _hue(peak) == pytest.approx(_hue(sg.glow_color(CRYSTAL_RGB)), abs=0.02)


# --- путь 2 (родитель MIC металла -> CHAR_CostumeGlow_MIC) ---------------------------------------------------------

def test_b_only_mics_and_textures_change(base, built_b):
    assert len(_changed_outside(base, built_b, [])) == 0
    for mic in sg.METAL_MICS:
        assert mm.get_object_refs(built_b, mic, 'Parent') == [sg.COSTUME_GLOW_IMPORT]
    _, imp = _import_entry(built_b, sg.COSTUME_GLOW_IMPORT)
    assert built_b.names[imp[5]] == 'CHAR_CostumeGlow_MIC'
    _check_mics(base, built_b, 'CHAR_CostumeGlow_MIC', sg.crystal_color(_decoded(base, 'Tremor_A1_Diff'), sg.crystal_rect()))


def test_b_textures_same_as_path_one(built, built_b):
    for name in TEXTURES:
        e = built.export(name)
        assert bytes(built.data[e.offset:e.offset + e.size]) == bytes(built_b.data[e.offset:e.offset + e.size])


# --- расцветка ------------------------------------------------------------------------------------------------------

def test_palette_color_follows_its_crystals(palette):
    v, base, out = palette
    rgb = sg.crystal_color(_decoded(base, 'Tremor_A1_Diff'), sg.crystal_rect())
    assert np.abs(np.asarray(rgb) - v.crystal).max() < 8
    assert _hue(rgb) != pytest.approx(_hue(CRYSTAL_RGB), abs=0.05)
    _check_mics(base, out, 'CHAR_MetalGlow_MIC', rgb)


def test_palette_stray_glow_points_cleared(palette):
    # у расцветки под металлом есть точки Pmsk.G выше порога (камень с трещинами); металл их не читал, а со свечением
    # они бы загорелись — сборка их гасит
    v, base, out = palette
    edit = MeshEdit.load(base)
    crystal = sg.crystal_mask(edit, sg.crystal_rect(), 2048)
    metal_rest, others = _metal_not_crystal(edit, crystal)
    g0, g1 = _decoded(base, 'Tremor_A1_Pmsk')[..., 1], _decoded(out, 'Tremor_A1_Pmsk')[..., 1]
    assert (metal_rest & (g0 >= sg.G_ON)).sum() > 0
    assert not (metal_rest & (g1 >= sg.G_ON)).any()
