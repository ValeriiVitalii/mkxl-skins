"""Свечение кристаллов «Друзы» («Набор 1», пункт glow): шаг сборки поверх пакета, в котором уже есть «Друза».

Кристаллы — треугольники секции 0, а её материал TR_A1_Metal_MIC (и копия TR_A1_Metal_AP_MIC для кнопки Option)
наследует CHAR_Metal_MIC: у его материала нет EmissiveColor, светиться он не может. Свечение есть у
CHAR_MetalGlow_MIC (тот же металл плюс GLOW_*) и у CHAR_CostumeGlow_MIC; у обоих маска свечения — Pmsk.G с порогом
0.02, цвет и сила — GLOW_Color и GLOW_MaxBright (glow_probe.py, glow_probe_dxbc.py, журнал plans/set1-glow-plan.md).
Металл без свечения Pmsk.R и Pmsk.G не читает вовсе, поэтому G можно писать, не меняя вид остальной брони.

build(out, base)   — путь 1: запись импорта CHAR_Metal_MIC в таблице импортов перенаправлена на CHAR_MetalGlow_MIC
                     (имя и GUID цели); вид металла не меняется, но так в проекте ещё не делали.
build_b(out, base) — путь 2: родитель обеих MIC металла — уже имеющийся в пакете импорт CHAR_CostumeGlow_MIC;
                     обычная правка объектов, но весь металл секции 0 переходит на шейдер ткани.
В обоих: Pmsk.G = вес свечения в точках кристаллов, Diff.A = 255 там же, в MIC добавлены GLOW_Color и GLOW_MaxBright.

Запуск: ../../../../.venv/bin/python set1_glow.py — собирает build/set1-tests/glow/ и glow-b/ и лист img/set1_glow_build.jpg.
"""
import os
import struct
import tempfile

import numpy as np
from PIL import Image, ImageFilter

from donor import ROOT       # первым: добавляет корень проекта в путь импорта
import mkx_material as mm
import mkx_texture
from build_set1_belt import write_blocks
from druza_mesh import ATLAS_SECTIONS, _orig, _rows, free_rects, raster
from druza_paint import _inclusions, _rect_local, _rect_px, _smooth
from mkx_package import Package
from slots import MeshEdit, find_slot

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, 'build', 'druza-skins', 'tremor-set1', 'belt', 'CHAR_Tremor_A.xxx')   # только читать
PALETTE = os.path.join(HERE, 'build', 'druza-skins', 'tremor-blood-crystal-set1', 'belt', 'CHAR_Tremor_A.xxx')
ORIGINAL = os.path.join(ROOT, 'backup', 'CHAR_Tremor_A.xxx')
OUT = os.path.join(HERE, 'build', 'set1-tests', 'glow', 'CHAR_Tremor_A.xxx')
OUT_B = os.path.join(HERE, 'build', 'set1-tests', 'glow-b', 'CHAR_Tremor_A.xxx')
SHEET = os.path.join(HERE, 'img', 'set1_glow_build.jpg')
SHOTS = [(0.45, (0, 0, 176), 9.5), (np.pi - 0.5, (0, 0, 176), 9.5)]
SIZE = 2048

METAL_MICS = ('TR_A1_Metal_MIC', 'TR_A1_Metal_AP_MIC')
METAL_IMPORT, COSTUME_GLOW_IMPORT = -101, -97          # CHAR_Metal_MIC, CHAR_CostumeGlow_MIC (сверяются по имени)
METAL_GLOW = 'CHAR_MetalGlow_MIC'
# Запись импорта хранит GUID объекта-цели (у -101 и -97 он равен GUID экспорта в Startup.xxx); это GUID MetalGlow
METAL_GLOW_GUID = bytes.fromhex('5eb72303c6f3ef42a72220be6d4083a8')
IMPORT_SIZE, IMPORT_OFFSET_OFF = 44, 0x51
# Умолчания родителей для скаляров, которые MIC металла может снять, освобождая место (у базовых MIC своих
# параметров нет, это значения материала; тест сверяет их со Startup.xxx)
PARENT_DEFAULTS = {
    'CHAR_MetalGlow_MIC': {'PRIMARY_DetailNormal_Tiling': 1.0, 'PRIMARY_DetailNormal_Blend': 1.0,
                           'PRIMARY_Roughness': 0.4, 'PRIMARY_Specularity': 1.0, 'PRIMARY_Metallic': 0.95},
    'CHAR_CostumeGlow_MIC': {'PRIMARY_DetailNormal_Tiling': 50.0, 'PRIMARY_DetailNormal_Blend': 1.0,
                             'PRIMARY_Roughness': 0.55, 'PRIMARY_Specularity': 0.2, 'PRIMARY_Metallic': 0.0},
}
# Дочь CHAR_CostumeGlow_MIC в этом же пакете: её элементы GLOW_* несут GUID выражений CostumeGlow. Для MetalGlow
# GUID чужие, поэтому там элементы пишутся без GUID (движок находит параметры по имени)
GLOW_TEMPLATE = 'TR_A1_Rock_T1_Gold_MIC'

G_ON = 6                 # Pmsk.G из 0..255: шейдер свечения обнуляет маску при G/255 < 0.02
GLOW_MAX_BRIGHT = 2.0    # при GLOW_Speed = 0 и GLOW_MinBright = 0 пульсация даёт ×0.5: ядро светит GLOW_Color × 1.0
PULSE = 0.5
SUNK = 0.15              # доля длины шипа от основания, утопленная в плиту (2 см): там вес 0, это и отступ от плиты
RISE = 0.25              # на какой доле длины выше SUNK вес доходит до полного
FADE_PX = 8              # точки атласа 2048: к боковым краям прямоугольника (шов граней) вес гаснет
INCLUSION_DIM = 0.5      # зелёные пятна внутри кристалла светят вдвое слабее — рисунок кристалла виден и в свечении
COLOR_B_MAX = 0.5        # цвет кристалла берётся с нижней половины шипа: выше яркость доходит до 255 и обрезается
EDGE_PX = 1.5            # ширина тёмных рёбер, как в druza_paint._crystal


def crystal_rect(orig=None):
    """Прямоугольник кристаллов в атласе (доли 0..1). Ищется по оригиналу, как его искала сборка «Друзы»."""
    if orig is None:
        orig = MeshEdit.load(Package.load(ORIGINAL))
    return free_rects(orig, find_slot(orig, 1))[1]


def _live_rows(edit, sections):
    tris, _ = _orig(edit)
    rows = _rows(edit, sections)
    return rows[np.ptp(tris[rows], axis=1) > 0]


def crystal_rows(edit, rect):
    """Живые треугольники секции 0, вся развёртка которых лежит в прямоугольнике кристаллов."""
    tris, uv = _orig(edit)
    rows = _live_rows(edit, (0,))
    u = np.mod(uv[tris[rows]], 1.0)
    u0, v0, u1, v1 = rect
    eps = 1e-3
    inside = ((u[..., 0] >= u0 - eps) & (u[..., 0] <= u1 + eps) & (u[..., 1] >= v0 - eps) & (u[..., 1] <= v1 + eps)).all(1)
    return rows[inside]


def crystal_mask(edit, rect, size=SIZE):
    """Точки атласа, которые читают только кристаллы: внутри прямоугольника, под ними и ни под чем другим."""
    tris, uv = _orig(edit)
    own = crystal_rows(edit, rect)
    others = np.setdiff1d(_live_rows(edit, ATLAS_SECTIONS), own)
    x0, y0, x1, y1 = _rect_px(rect, size)
    box = np.zeros((size, size), bool)
    box[y0:y1, x0:x1] = True
    return box & raster(uv[tris[own]], size) & ~raster(uv[tris[others]], size)


def glow_weight(edit, rect, size=SIZE):
    """Вес свечения 0..1: ядро шипа полное, к основанию (в плите) и к шву граней гаснет, зелёные пятна слабее."""
    ys, xs, a, b = _rect_local(rect, size)
    x0, _, x1, _ = _rect_px(rect, size)
    side = np.minimum(xs + 0.5 - x0, x1 - xs - 0.5) * SIZE / size
    w = _smooth(SUNK, SUNK + RISE, b) * _smooth(0, FADE_PX, side) * (1 - INCLUSION_DIM * _inclusions(a, b))
    out = np.zeros((size, size))
    out[ys, xs] = w
    return out * crystal_mask(edit, rect, size)


def crystal_color(diff, rect):
    """Цвет кристаллов (sRGB 0..255), каким его красила «Друза»: светлота шипа и зелёные пятна сняты обратно."""
    size = diff.shape[0]
    ys, xs, a, b = _rect_local(rect, size)
    x0, y0, x1, y1 = _rect_px(rect, size)
    long_px = max(x1 - x0, y1 - y0)
    edge = np.abs(a * 6 - np.round(a * 6)) * long_px / 6 < EDGE_PX
    ok = (_inclusions(a, b) == 0) & ~edge & (b < COLOR_B_MAX)
    rgb = diff[ys[ok], xs[ok], :3] / (0.72 + 0.40 * b[ok])[:, None]
    return np.median(rgb, axis=0)


def glow_color(rgb):
    """GLOW_Color: линейный цвет кристалла, самый яркий канал = 1 (силу задаёт GLOW_MaxBright)."""
    c = np.asarray(rgb, 'f8')[:3] / 255
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    lin = lin / lin.max()
    return (float(lin[0]), float(lin[1]), float(lin[2]), 1.0)


def _import_at(pkg, index):
    return struct.unpack_from('<Q', pkg.data, IMPORT_OFFSET_OFF)[0] + (-index - 1) * IMPORT_SIZE


def _import_name(pkg, index):
    entry = struct.unpack_from('<11i', pkg.data, _import_at(pkg, index))
    return pkg._fname(entry[5], entry[6])


def _check_import(pkg, index, name):
    if _import_name(pkg, index) != name:
        raise ValueError(f'импорт {index}: {_import_name(pkg, index)}, а ждали {name}')


def retarget_metal_import(pkg):
    """Путь 1: импорт CHAR_Metal_MIC становится CHAR_MetalGlow_MIC того же внешнего пакета BaseMaterials."""
    _check_import(pkg, METAL_IMPORT, 'CHAR_Metal_MIC')
    at = _import_at(pkg, METAL_IMPORT)
    struct.pack_into('<ii', pkg.data, at + 20, pkg.names.index(METAL_GLOW), 0)
    pkg.data[at + 28:at + 44] = METAL_GLOW_GUID


def reparent_to_costume_glow(pkg, mic):
    """Путь 2: Parent MIC -> импорт CHAR_CostumeGlow_MIC, которым в пакете уже пользуются TR_A1_Rock_*."""
    _check_import(pkg, COSTUME_GLOW_IMPORT, 'CHAR_CostumeGlow_MIC')
    slot = mm._ref_slots(pkg, mic, 'Parent')[0]
    struct.pack_into('<i', pkg.data, slot, COSTUME_GLOW_IMPORT)


def _scalar_elements(pkg, mic):
    """Как mkx_material._vector_elements, для скаляров: имя -> ((элемент, место значения), (без GUID, место))."""
    for s in mm._tag_list(pkg, pkg.export(mic).offset)[0]:
        if s.name != 'ScalarParameterValues':
            continue
        q, out = s.value + 4, {}
        for _ in range(struct.unpack_from('<i', pkg.data, s.value)[0]):
            spans, end = mm._tag_list(pkg, q)
            by = {e.name: e for e in spans}
            whole = bytes(pkg.data[q:end])
            guid, value = by['ExpressionGUID'], by['ParameterValue'].value
            slim = whole[:guid.start - q] + whole[guid.end - q:]
            slim_value = value - (guid.end - guid.start if guid.start < value else 0)
            out[mm._name(pkg, by['ParameterName'].value)] = ((whole, value - q), (slim, slim_value - q))
            q = end
        return out
    raise KeyError(f'{mic}: нет скалярных параметров')


def add_glow_params(pkg, mic, parent, color, max_bright=GLOW_MAX_BRIGHT):
    """Добавляет MIC параметры GLOW_Color и GLOW_MaxBright при том же размере объекта.

    Место берётся у скаляров, равных умолчанию нового родителя (вид от этого не меняется), — снимается столько,
    сколько нужно, — и у повторов в ReferencedTextures (их оставляет mkx_material как заполнитель). Остаток
    заполняется повторами ссылок, как в mkx_material.add_vector_params.
    """
    exp = pkg.export(mic)
    spans, tags_end = mm._tag_list(pkg, exp.offset)
    by = {s.name: s for s in spans}
    scalars = mm._param_elements(pkg, by['ScalarParameterValues'])
    vectors = mm._param_elements(pkg, by['VectorParameterValues']) if 'VectorParameterValues' in by else []
    if 'GLOW_Color' in dict(vectors) or 'GLOW_MaxBright' in dict(scalars):
        raise KeyError(f'{mic}: параметры свечения уже есть')
    values = mm.scalar_params(pkg, mic)
    defaults = PARENT_DEFAULTS[parent]
    droppable = [k for k, _ in scalars if k in defaults and abs(values[k] - defaults[k]) < 1e-6]
    if 'VectorParameterValues' not in by:
        order = [s.name for s in mm._tag_list(pkg, pkg.export(GLOW_TEMPLATE).offset)[0]]
        after = order[order.index('VectorParameterValues') + 1:]
        at = next((i for i, s in enumerate(spans) if s.name in after), len(spans))
        spans = spans[:at] + [mm._vector_elements(pkg, GLOW_TEMPLATE)[0]] + spans[at:]
    vec_raw, vec_slim = mm._vector_elements(pkg, GLOW_TEMPLATE)[1]['GLOW_Color']
    sca_raw, sca_slim = _scalar_elements(pkg, GLOW_TEMPLATE)['GLOW_MaxBright']
    forms = [(vec_raw, sca_raw), (vec_raw, sca_slim), (vec_slim, sca_slim)] if parent == 'CHAR_CostumeGlow_MIC' \
        else [(vec_slim, sca_slim)]
    refs = list(dict.fromkeys(mm.get_object_refs(pkg, mic, 'ReferencedTextures')))
    tail = bytes(pkg.data[tags_end - 8:exp.offset + exp.size])

    def assemble(drop, vec, sca, refs):
        v = bytearray(vec[0])
        mm.COLOR.pack_into(v, vec[1], *color)
        s = bytearray(sca[0])
        struct.pack_into('<f', s, sca[1], max_bright)
        arrays = {'VectorParameterValues': [raw for _, raw in vectors] + [bytes(v)],
                  'ScalarParameterValues': [raw for k, raw in scalars if k not in drop] + [bytes(s)],
                  'ReferencedTextures': [struct.pack('<i', r) for r in refs]}
        return b''.join(mm._array_tag(pkg, sp, arrays[sp.name]) if sp.name in arrays else bytes(pkg.data[sp.start:sp.end])
                        for sp in spans) + tail

    for n in range(len(droppable) + 1):
        for vec, sca in forms:
            slack = exp.size - len(assemble(droppable[:n], vec, sca, refs))
            if slack >= 0 and slack % 4 == 0:
                block = assemble(droppable[:n], vec, sca, refs + [refs[i % len(refs)] for i in range(slack // 4)])
                assert len(block) == exp.size
                pkg.data[exp.offset:exp.offset + exp.size] = block
                return droppable[:n], vec is vec_raw
    raise ValueError(f'{mic}: параметрам свечения не хватает места в {exp.size} байт')


def paint(edit, rect, pmsk, diff):
    """Pmsk.G = вес свечения в точках кристаллов, 0 там, где металл вне кристаллов читал бы G выше порога;
    Diff.A = 255 в точках кристаллов: шейдер умножает свечение на затенение из Diff.A."""
    size = pmsk.size[0]
    crystal = crystal_mask(edit, rect, size)
    weight = glow_weight(edit, rect, size)
    tris, uv = _orig(edit)
    others = raster(uv[tris[_rows(edit, (1, 2, 3, 6, 7))]], size)
    metal = raster(uv[tris[_live_rows(edit, (0,))]], size) & ~crystal
    p = np.asarray(pmsk.convert('RGBA')).copy()
    stray = metal & ~others & (p[..., 1] >= G_ON)
    p[..., 1][crystal] = np.round(255 * weight[crystal]).astype('u1')
    p[..., 1][stray] = 0
    d = np.asarray(diff.convert('RGBA')).copy()
    d[..., 3][crystal] = 255
    return Image.fromarray(p, 'RGBA'), Image.fromarray(d, 'RGBA'), int(stray.sum())


def _build(out, base, path):
    pkg = Package.load(base)
    edit = MeshEdit.load(pkg)
    rect = crystal_rect()
    diff_img = mkx_texture.decode_mip(pkg, mkx_texture.read_texture(pkg, 'Tremor_A1_Diff').mips[0])
    rgb = crystal_color(np.asarray(diff_img.convert('RGBA')).astype('f8'), rect)
    color = glow_color(rgb)
    if path == 'metal-glow':
        parent = METAL_GLOW
        retarget_metal_import(pkg)
    else:
        parent = 'CHAR_CostumeGlow_MIC'
        for mic in METAL_MICS:
            reparent_to_costume_glow(pkg, mic)
    for mic in METAL_MICS:
        dropped, guid = add_glow_params(pkg, mic, parent, color)
        print(f'{mic}: родитель {parent}, GLOW_Color {tuple(round(c, 3) for c in color)}, GLOW_MaxBright {GLOW_MAX_BRIGHT};'
              f' сняты равные умолчанию {dropped}; элементы {"с GUID" if guid else "без GUID"}')
    pmsk_img = mkx_texture.decode_mip(pkg, mkx_texture.read_texture(pkg, 'Tremor_A1_Pmsk').mips[0])
    pmsk_new, diff_new, stray = paint(edit, rect, pmsk_img, diff_img)
    print(f'цвет кристаллов основы {np.round(rgb).astype(int).tolist()}; погашено точек Pmsk.G вне кристаллов: {stray}')
    for name, img in (('Tremor_A1_Pmsk', pmsk_new), ('Tremor_A1_Diff', diff_new)):
        print(f'{name}: перекодировано блоков BC7 {write_blocks(pkg, name, img)}')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    pkg.save(out, target_size=os.path.getsize(base))
    print(f'сохранено {out}: {os.path.getsize(out)} байт, основа {os.path.getsize(base)} байт')
    return out


def build(out, base):
    return _build(out, base, 'metal-glow')


def build_b(out, base):
    return _build(out, base, 'costume-glow')


def _metal_parent(pkg):
    ref = mm.get_object_refs(pkg, METAL_MICS[0], 'Parent')[0]
    return _import_name(pkg, ref) if ref < 0 else pkg.exports[ref - 1].name


def emissive_texture(pkg):
    """Свечение металла по атласу (линейное, RGB) так, как его посчитает шейдер из записанного в пакете:
    Pmsk.G с порогом × GLOW_Color × GLOW_MaxBright × пульсация, только в точках живых треугольников секции 0."""
    if _metal_parent(pkg) not in PARENT_DEFAULTS:
        return np.zeros((SIZE, SIZE, 3))
    g = np.asarray(mkx_texture.decode_mip(pkg, mkx_texture.read_texture(pkg, 'Tremor_A1_Pmsk').mips[0]).convert('RGBA'))[..., 1] / 255
    g = np.where(g >= G_ON / 255 - 1e-9, g, 0)
    color = np.asarray(mm.vector_params(pkg, METAL_MICS[0]).get('GLOW_Color', (0, 0, 0, 1))[:3])
    bright = mm.scalar_params(pkg, METAL_MICS[0]).get('GLOW_MaxBright', 0.0)
    edit = MeshEdit.load(pkg)
    tris, uv = _orig(edit)
    metal = raster(uv[tris[_live_rows(edit, (0,))]], SIZE)
    return (g * metal)[..., None] * color * bright * PULSE


def _glow_layer(model, emissive, shot, ss=2, size=(760, 760)):
    """Кадр одного свечения: металл с текстурой свечения, всё остальное — чёрное (закрывает то, что сзади).
    Нормали смотрят в камеру, чтобы рендер не добавлял блик и свечение края."""
    from ideas_lib import HIDDEN
    from render import Canvas
    yaw, center, scale = shot
    c = Canvas(size[0] * ss, size[1] * ss, center, scale * ss, yaw=yaw, bg=(0, 0, 0))
    P = model.P.astype('f4')
    N = np.tile(c.rot[0], (len(P), 1)).astype('f4')
    lin = np.clip(emissive, 0, 1)
    srgb = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)
    tex = Image.fromarray((srgb * 255).astype('u1'))
    for i, sec in enumerate(model.m.sections):
        if model.mats[sec.material] in HIDDEN:
            continue
        if i == 0:
            c.draw(P, N, model.tris(i), model.UV.astype('f4'), tex)
        else:
            c.draw(P, N, model.tris(i), color=(0, 0, 0))
    return np.asarray(c.image().resize(size, Image.LANCZOS)).astype('f4')


def glow_shot(model, emissive, shot, dim=0.55):
    """Тёмный кадр плюс свечение: само свечение на кристаллах и ореол (размытие трёх радиусов, как в ideas_lib)."""
    img = np.asarray(model.shot(*shot, dim=dim)).astype('f4')
    layer = _glow_layer(model, emissive, shot)
    out = img + layer
    g = Image.fromarray(layer.astype('u1'))
    for r, k in ((5, 0.30), (16, 0.35), (44, 0.35)):
        out += np.asarray(g.filter(ImageFilter.GaussianBlur(r))).astype('f4') * k
    return Image.fromarray(np.clip(out, 0, 255).astype('u1'))


def render_sheet(base, built, path=SHEET, palette=None,
                 title='Набор 1: свечение кристаллов (по записанному в пакете; имитация — вне игры не проверить)'):
    from ideas_lib import Model, sheet
    pairs = [(base, built, 'Набор 1')] + ([(*palette, 'Кровавый кристалл')] if palette else [])
    cells = []
    for k, (a_path, b_path, label) in enumerate(pairs):
        a, b = Model(a_path), Model(b_path)
        em = emissive_texture(b.pkg)
        for shot in (SHOTS if k == 0 else SHOTS[:1]):
            cells += [(a.shot(*shot, dim=0.55), f'{label}: без свечения'), (glow_shot(b, em, shot), f'{label}: со свечением')]
    return sheet(cells, 2, path, title)


if __name__ == '__main__':
    build(OUT, BASE)
    build_b(OUT_B, BASE)
    palette = None
    if os.path.exists(PALETTE):
        tmp = os.path.join(tempfile.mkdtemp(prefix='glow-'), 'CHAR_Tremor_A.xxx')
        palette = (PALETTE, build(tmp, PALETTE))
    print(f'лист: {render_sheet(BASE, OUT, palette=palette)}')
