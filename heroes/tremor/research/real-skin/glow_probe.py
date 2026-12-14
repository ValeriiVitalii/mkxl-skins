"""Пробник пункта `glow`: материалы металла и кожи, родители в Startup.xxx, GlowMask, канал свечения в Pmsk.

Только читает: пакет «Друзы», оригинал из backup/ и Startup.xxx из папки игры. Что делает шейдер с текстурами,
выясняет glow_probe_dxbc.py. Итоги перенесены в журнал plans/set1-glow-plan.md.

Запуск: ../../../../.venv/bin/python glow_probe.py [пакет]
"""
import os
import struct
import sys

import numpy as np

from donor import GAME, ROOT       # первым: добавляет корень проекта в путь импорта
import mkx_material as mm
import mkx_texture
from druza_mesh import _orig, _rows, free_rects, raster
from mkx_package import Package
from slots import MeshEdit, find_slot

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, 'build', 'druza-skins', 'tremor-set1', 'belt', 'CHAR_Tremor_A.xxx')
PALETTE = os.path.join(HERE, 'build', 'druza-skins', 'tremor-blood-crystal-set1', 'belt', 'CHAR_Tremor_A.xxx')
ORIGINAL = os.path.join(ROOT, 'backup', 'CHAR_Tremor_A.xxx')
STARTUP = os.path.join(GAME, 'Startup.xxx')
LIB = 'MaterialLibraries.CHAR_MaterialLibrary.BaseMaterials.'
BASE_MATERIALS = ('CHAR_Metal', 'CHAR_MetalGlow', 'CHAR_CostumeGlow', 'CHAR_SkinGlow', 'CHAR_Skin', 'CHAR_Costume')
G_ON = 0.02 * 255           # порог шейдера: Pmsk.G < 0.02 свечения не даёт (см. glow_probe_dxbc.py)
IMPORT_SIZE, EXPORT_SIZE = 44, 88
IMPORT_COUNT_OFF, IMPORT_OFFSET_OFF = 0x4D, 0x51
EXPORT_COUNT_OFF, EXPORT_OFFSET_OFF = 0x41, 0x45


class Objects:
    """Полные имена объектов пакета (с внешними) — у mkx_package их нет, а в Startup имена повторяются."""

    def __init__(self, pkg):
        self.p, d = pkg, pkg.data
        n, at = struct.unpack_from('<I', d, IMPORT_COUNT_OFF)[0], struct.unpack_from('<Q', d, IMPORT_OFFSET_OFF)[0]
        self.import_at = at
        self.imports = [struct.unpack_from('<11i', d, at + i * IMPORT_SIZE) for i in range(n)]
        n, at = struct.unpack_from('<I', d, EXPORT_COUNT_OFF)[0], struct.unpack_from('<Q', d, EXPORT_OFFSET_OFF)[0]
        self.raw = [struct.unpack_from('<22i', d, at + i * EXPORT_SIZE) for i in range(n)]
        self._by = None

    def full(self, i):
        if i > 0:
            outer = self.raw[i - 1][2]
            return (self.full(outer) + '.' if outer else '') + self.p.exports[i - 1].name
        if i < 0:
            imp = self.imports[-i - 1]
            return (self.full(imp[4]) + '.' if imp[4] else '') + self.p._fname(imp[5], imp[6])
        return 'None'

    def index(self, full):
        if self._by is None:
            self._by = {self.full(i + 1): i + 1 for i in range(len(self.p.exports))}
        return self._by[full]

    def export_guid(self, i):
        return struct.pack('<4i', *self.raw[i - 1][5:9])

    def import_guid(self, i):
        return struct.pack('<4i', *self.imports[-i - 1][7:11])


def _param_slots(pkg, offset, prop):
    """Как mkx_material._param_slots, но по смещению объекта: в пакете есть MIC с одинаковыми именами."""
    for s in mm._tag_list(pkg, offset)[0]:
        if s.name != prop:
            continue
        q, slots = s.value + 4, {}
        for _ in range(struct.unpack_from('<i', pkg.data, s.value)[0]):
            spans, q = mm._tag_list(pkg, q)
            by = {e.name: e for e in spans}
            slots[mm._name(pkg, by['ParameterName'].value)] = by['ParameterValue'].value
        return slots
    return None


def mic_info(pkg, objs, i):
    exp = pkg.exports[i - 1]
    by = {s.name: s for s in mm._tag_list(pkg, exp.offset)[0]}
    out = {'size': exp.size}
    if 'Parent' in by:
        out['parent'] = objs.full(struct.unpack_from('<i', pkg.data, by['Parent'].value)[0])
    for prop, key in (('TextureParameterValues', 'textures'), ('ScalarParameterValues', 'scalars'),
                      ('VectorParameterValues', 'vectors')):
        slots = _param_slots(pkg, exp.offset, prop)
        if slots is None:
            continue
        if key == 'textures':
            out[key] = {k: objs.full(struct.unpack_from('<i', pkg.data, v)[0]).split('.')[-1] for k, v in slots.items()}
        elif key == 'scalars':
            out[key] = {k: round(struct.unpack_from('<f', pkg.data, v)[0], 3) for k, v in slots.items()}
        else:
            out[key] = {k: tuple(round(x, 3) for x in mm.COLOR.unpack_from(pkg.data, v)) for k, v in slots.items()}
    return out


def uniforms(pkg, tail):
    """Списки однородных выражений из хвоста скомпилированного материала: векторы, скаляры, текстуры.
    Порядок списков = номера UniformPixelVector_k, UniformPixelScalars_(k//4), PixelTexture2D_k в шейдере."""
    name = lambda at: pkg.names[struct.unpack_from('<i', tail, at)[0]]

    def one(pos):
        kind = name(pos).replace('FMaterialUniformExpression', '')
        pos += 8
        if kind == 'VectorParameter':
            return (kind, name(pos), struct.unpack_from('<4f', tail, pos + 8)), pos + 24
        if kind == 'ScalarParameter':
            return (kind, name(pos), struct.unpack_from('<f', tail, pos + 8)[0]), pos + 12
        if kind in ('Time', 'RealTime'):
            return (kind,), pos
        if kind == 'TextureParameter':
            return (kind, name(pos), struct.unpack_from('<i', tail, pos + 8)[0]), pos + 16
        if kind == 'Texture':
            return (kind, struct.unpack_from('<i', tail, pos)[0]), pos + 8
        if kind == 'Constant':
            return (kind, struct.unpack_from('<4f', tail, pos)), pos + 17
        if kind in ('Sine', 'Floor', 'Ceil', 'Frac', 'Abs', 'Periodic', 'SquareRoot', 'Length'):
            sub, pos = one(pos)
            if kind == 'Sine':
                pos += 4
            return (kind, sub), pos
        if kind in ('FoldedMath', 'Max', 'Min', 'Clamp', 'AppendVector'):
            a, pos = one(pos)
            b, pos = one(pos)
            if kind == 'Clamp':
                c, pos = one(pos)
                return (kind, a, b, c), pos
            if kind == 'FoldedMath':
                return (kind, a, b, tail[pos]), pos + 1
            if kind == 'AppendVector':
                return (kind, a, b), pos + 4
            return (kind, a, b), pos
        raise ValueError(f'неизвестное выражение {kind} в {pos}')

    pos, out = 28, []          # до 28: служебные поля и GUID материала (байты 8..24)
    for _ in range(3):
        count = struct.unpack_from('<i', tail, pos)[0]
        pos += 4
        items = []
        for _ in range(count):
            it, pos = one(pos)
            items.append(it)
        out.append(items)
    return out


def material_tail(pkg, i):
    exp = pkg.exports[i - 1]
    _, end = mm._tag_list(pkg, exp.offset)
    return bytes(pkg.data[end:exp.offset + exp.size])


def base_material(startup, objs, stem):
    """Родительская MIC в Startup и её материал: параметры по умолчанию, есть ли EmissiveColor, GUID."""
    mic = objs.index(LIB + stem + '_MIC')
    mat = objs.index(LIB + stem + '_MAT')
    spans, _ = mm._tag_list(startup, startup.exports[mat - 1].offset)
    tail = material_tail(startup, mat)
    vec, sca, tex = uniforms(startup, tail)
    mic_spans, _ = mm._tag_list(startup, startup.exports[mic - 1].offset)
    parent = next(objs.full(struct.unpack_from('<i', startup.data, s.value)[0]) for s in mic_spans if s.name == 'Parent')
    own = {k: v for k, v in mic_info(startup, objs, mic).items() if k in ('scalars', 'vectors', 'textures')}
    return {
        'mic_guid': objs.export_guid(mic).hex(), 'mic_parent': parent.split('.')[-1], 'mic_own': own,
        'mat_guid': tail[8:24].hex(), 'emissive': any(s.name == 'EmissiveColor' for s in spans),
        'flags': sorted(s.name for s in spans if s.typ == 'BoolProperty'),
        'vectors': [(v[1], tuple(round(x, 3) for x in v[2])) if v[0] == 'VectorParameter' else v[0] for v in vec],
        'scalars': [(s[1], round(s[2], 3)) if s[0] == 'ScalarParameter' else s[0] for s in sca],
        'textures': [t[1] if t[0] == 'TextureParameter' else t[0] for t in tex],
    }


def section0_glow_points(pkg):
    """Сколько точек Pmsk под живыми треугольниками секции 0 уже переходят порог свечения."""
    edit = MeshEdit.load(pkg)
    tris, uv = _orig(edit)
    rows = _rows(edit, (0,))
    live = rows[np.ptp(tris[rows], axis=1) > 0]
    metal = raster(uv[tris[live]], 2048)
    others = raster(uv[tris[_rows(edit, (1, 2, 3, 6, 7))]], 2048)
    tex = mkx_texture.read_texture(pkg, 'Tremor_A1_Pmsk')
    g = np.asarray(mkx_texture.decode_mip(pkg, tex.mips[0]).convert('RGBA'))[..., 1].astype(int)
    on = g >= G_ON
    return {'металл': int(metal.sum()), 'G max под металлом': int(g[metal].max()), 'G>=порога под металлом': int((metal & on).sum()),
            'из них только металл': int((metal & on & ~others).sum()),
            'доля G>=порога у других секций': round(float((others & on).sum() / others.sum()), 3)}


def texture_facts(pkg):
    out = {}
    for n in ('Tremor_A1_GlowMask', 'Tremor_A1_Pmsk', 'Tremor_A1_Diff'):
        t = mkx_texture.read_texture(pkg, n)
        out[n] = f'{t.width}x{t.height} формат {t.format}{" (BC7)" if t.format == mkx_texture.PF_BC7 else ""} sRGB {t.srgb} уровней {len(t.mips)}'
    gm = np.asarray(mkx_texture.decode_mip(pkg, mkx_texture.read_texture(pkg, 'Tremor_A1_GlowMask').mips[0]).convert('RGBA'))
    out['GlowMask RGBA среднее'] = gm.reshape(-1, 4).mean(0).round(1).tolist()
    out['GlowMask доля G>8'] = round(float((gm[..., 1] > 8).mean()), 3)
    return out


def who_reads(pkg, objs, texture):
    users = []
    for i, e in enumerate(pkg.exports):
        if e.class_name != 'MaterialInstanceConstant':
            continue
        for param, at in (_param_slots(pkg, e.offset, 'TextureParameterValues') or {}).items():
            if objs.full(struct.unpack_from('<i', pkg.data, at)[0]).endswith(texture):
                users.append((objs.full(i + 1), param, mic_info(pkg, objs, i + 1).get('parent', '').split('.')[-1]))
    return users


def main(path=BASE):
    pkg = Package.load(path)
    objs = Objects(pkg)
    print(f'== пакет {os.path.relpath(path, HERE)}')
    for name in ('TR_A1_Metal_MIC', 'TR_A1_Metal_AP_MIC', 'TR_A1_Skin_MIC', 'TR_A1_Skin_T1_Molten_MIC',
                 'TR_A1_Skin_T1_Crystal_MIC', 'TR_A1_Rock_T1_Gold_MIC', 'TR_A1_Rock_T3_MIC'):
        print(f'  {name}: {mic_info(pkg, objs, mm.object_ref(pkg, name))}')
    print('  импорты базовых материалов:')
    for i in range(len(objs.imports)):
        full = objs.full(-i - 1)
        if '.BaseMaterials.' in full:
            print(f'    {-i - 1}: {full}  GUID {objs.import_guid(-i - 1).hex()}  запись в {objs.import_at + i * IMPORT_SIZE:#x}')
    users = {}
    for i, e in enumerate(pkg.exports):
        if e.class_name == 'MaterialInstanceConstant':
            par = mic_info(pkg, objs, i + 1).get('parent', '')
            users.setdefault(par.split('.')[-1], []).append(objs.full(i + 1))
    print('  кто наследует CHAR_Metal_MIC:', users.get('CHAR_Metal_MIC'))
    print('  кто наследует CHAR_CostumeGlow_MIC:', users.get('CHAR_CostumeGlow_MIC'))
    print('  кто читает Tremor_A1_GlowMask:', who_reads(pkg, objs, 'Tremor_A1_GlowMask'))
    print('  текстуры:', texture_facts(pkg))
    for p in (path, PALETTE):
        if os.path.exists(p):
            print(f'  Pmsk.G под секцией 0 ({os.path.relpath(p, HERE)}):', section0_glow_points(Package.load(p)))
    orig = MeshEdit.load(Package.load(ORIGINAL))
    slab, crystal = free_rects(orig, find_slot(orig, 1))
    print('  прямоугольники атласа 2048 (из оригинала): плита', [round(c * 2048) for c in slab],
          'кристаллы', [round(c * 2048) for c in crystal])

    if not os.path.exists(STARTUP):
        print('Startup.xxx не найден — родительские материалы не прочитать')
        return
    startup = Package.load(STARTUP)
    sobjs = Objects(startup)
    print('== Startup.xxx, BaseMaterials')
    for stem in BASE_MATERIALS:
        info = base_material(startup, sobjs, stem)
        print(f'  {stem}_MIC -> {info["mic_parent"]}: GUID MIC {info["mic_guid"]}, GUID материала {info["mat_guid"]}')
        print(f'     свои параметры {stem}_MIC: {info["mic_own"]}')
        print(f'     EmissiveColor: {info["emissive"]}; флаги: {info["flags"]}')
        print(f'     векторы: {info["vectors"]}')
        print(f'     скаляры: {info["scalars"]}')
        print(f'     текстуры: {info["textures"]}')


if __name__ == '__main__':
    main(*sys.argv[1:])
