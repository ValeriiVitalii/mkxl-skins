"""Два скина турнирного Рейдена (CHAR_Raiden_B): «Багровый монах» с красными молниями и «Лиловая буря» с
пурпурными. Цвета выбраны на листе skins/concepts/raiden-tournament/sheet_final.jpg (варианты final_1_red и
final_2_violet): каждый цвет — то, как освещённая часть зоны выглядит на экране.

Покраска — функции пакет -> пакет того же размера (PAINTERS). Поэтому они лягут и поверх пакета с экипировкой:
сначала геометрия, потом краска.

Что красится:
- CHAR_Raiden_B: оттенки кимоно, обмоток, пояса с воротом, капюшона (основная окраска и Option), свечение
  глаз; кромка вспышек тела FX_EdgeColor — только с --edge. Шляпа остаётся соломенной (см. Skin.hat);
- Char_Raiden_B_ScriptAssets: частицы молний и их свет, цветные текстуры молний, свечение шляпы третьей вариации;
  свет сцен рентгена (LightColor у MwyActorFactoryFXLight и MwyActorFactoryPointLightMovable) — только с
  --scene-lights;
- TRAIT_Raiden1/2/3_ScriptAssets: частицы и текстуры эффектов, которых нет в пакете костюма (искры у рук
  «Бога грома», молнии на теле и телепорты Вытеснителя, ловушка «Повелителя бурь»). Эти пакеты общие для всех
  костюмов Рейдена.

Игра при запуске сверяет хеш начала каждого пакета (mkx_hvs). Package.save сохраняет сжатую длину блоков в
проверяемой части и дословно оставляет команды LZO в окнах хеша, поэтому частицы и текстуры красятся во всех
трёх TRAIT-пакетах. Нельзя менять только замороженные байты (mkx_hvs.frozen_ranges): таблица цвета или текстура,
которая их задевает, пропускается и попадает в отчёт. Итог сверяет mkx_hvs.check.

Запуск из корня репозитория (оригиналы пакетов — в tools/backup/):
    .venv/bin/python heroes/raiden/paint_raiden_tournament.py tools/out [--skin crimson] [--edge] [--scene-lights]
        [--id-prefix ...]
"""
import argparse
import dataclasses
import hashlib
import json
import os
import struct
import sys
from dataclasses import dataclass

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.abspath(os.path.join(HERE, '..', '..', 'tools'))
sys.path.insert(0, TOOLS)

import make_preview  # noqa: E402
import mkx_hvs  # noqa: E402
import mkx_material as mm  # noqa: E402
import mkx_particles  # noqa: E402
import mkx_texture  # noqa: E402
import skinpatch  # noqa: E402
from mkx_package import Package  # noqa: E402

BACKUP = os.path.join(TOOLS, 'backup')
CONCEPTS = os.path.join(HERE, 'skins', 'concepts', 'raiden-tournament')
LUMA = np.array((0.2126, 0.7152, 0.0722))

# Как выглядят на экране освещённые части зон в оригинале (оттенок 1): кадр
# skins/concepts/raiden-tournament/ingame_training_B.png, зоны paint_concepts.zones, среднее между 70-м и 97-м
# процентилями яркости. По этому кадру цвет на экране пропорционален оттенку: Option-обмотки с оттенком
# (1.5, 0.1, 0.1) и обесцвечиванием по модели выходят (62, 18, 18), в игре (60, 20, 21); Option-кимоно с 0.349 —
# (122, 128, 132) против (115, 123, 130).
LIT = {'kimono': (196, 206, 212), 'wraps': (38, 48, 64), 'band': (63, 68, 77), 'hat': (127, 118, 81),
       'hood': (67, 73, 82)}


@dataclass
class Skin:
    id: str
    title: str
    lightning: str
    main: dict    # kimono, wraps
    option: dict  # kimono, wraps
    band: str     # пояс, ворот, кант
    # Цвет шляпы на листе. Оттенками его не задать: шляпа тем же RA_B1_Leather_MIC, что капюшон, но в Pmsk лежит
    # вне слоёв оттенка и 9.12 в игре осталась соломенной. Нужна перерисовка шляпы в общей Raiden_B_DIFF.
    hat: str
    hood: str     # капюшон: по нему подобран оттенок RA_B1_Leather_MIC
    concept: str  # вариант в palette.json, из которого временное превью
    # Кромка вспышек тела FX_EdgeColor живёт в хвостах скомпилированных материалов. Холодный старт с ней прошёл
    # (9.12); по умолчанию выключена, пока пункты с кромкой тестовые.
    edge: bool = False
    # Свет сцен рентгена (SCENE_LIGHTS). Порядок байт FColor выведен из пакета, в игре не проверен; по умолчанию
    # выключен.
    scene_lights: bool = False
    # MIC -> поправка оттенка по каналам по кадру из игры, где модель промахнулась.
    gain: dict = dataclasses.field(default_factory=dict)


SKINS = {
    'crimson': Skin('raiden-colors-test-crimson', 'Багровый монах (тест)', '#ff1408',
                    {'kimono': '#641d1f', 'wraps': '#201c1e'}, {'kimono': '#38383a', 'wraps': '#ceb7a3'},
                    '#161616', '#2d261f', '#1c1a1a', 'final_1_red',
                    # При оттенке около 25 модель врёт: 9.12 обмотки вышли (245, 239, 230) вместо (206, 183, 163).
                    gain={'RA_B1_Cloth2_AP_MIC': (0.68, 0.56, 0.47)}),
    'violet': Skin('raiden-colors-test-violet', 'Лиловая буря (тест)', '#c020ff',
                   {'kimono': '#29282f', 'wraps': '#541f7e'}, {'kimono': '#88868f', 'wraps': '#3b1354'},
                   '#3c1458', '#39303c', '#1c1a20', 'final_2_violet'),
}

# Скаляры, которые MIC костюма задают равными умолчанию CHAR_Costume_MAT (Startup.xxx, все 20 копий; промежуточный
# CHAR_Costume_MIC переопределяет только SWEAT_RateMultiply). Их можно убрать ради места: вид не изменится.
COSTUME_DEFAULTS = {'PRIMARY_DetailNormal_Blend': 1.0, 'PRIMARY_Roughness': 0.55, 'PRIMARY_Specularity': 0.2,
                    'ALTERNATE_DetailNormal_Blend': 1.0, 'ALTERNATE_DetailNormal_Tiling': 50.0,
                    'ALTERNATE_Roughness': 0.5, 'ALTERNATE_Specularity': 0.5, 'ALTERNATE_Metallic': 0.0,
                    'ALTERNATE_SpecularTint': 0.0}
TINT_TEMPLATES = ['RA_B1_Cloth2_AP_MIC', 'RA_B1_Cloth1_AP_MIC']

EDGE_OLD = (0.75, 1.25, 1.5, 0.0)
EYES = ('RA_B_EyesMouth_MIC', 'RA_B_EyeFilm_MIC', 'RA_B_Xray_GN_Eyeball_MIC')
HAT_GLOW = ('Raiden_A_Hat_Trait3_MIC', 'GLOW_Color')
TEXTURES = ['FX_Electricity_ArcBolt_1_Diff', 'FX_Electricity_Growbolt_1_DiffA', 'FX_Electricity_Growbolt_2_DiffA',
            'FX_Electricity_Growbolt_3_DiffA', 'FX_Electricity_Growbolt_4_DiffA', 'FX_Electricity_TriBolt_DiffA',
            'FX_TYL_Electricity_2_Diff']
TRAIT_TEXTURES = ['FX_Electricity_TriBolt_DiffA', 'FX_TYL_Electricity_2_Diff']
BLUE = (180, 300)  # оттенки молний оригинала, градусы
# Источники света сцен рентгена Raiden_XRAY (и её вариантов _F, _GO, _MB, _MT) в Char_Raiden_B_ScriptAssets:
# 15 FXLight с LightColor 2d 87 ff 00 и 5 PointLightMovable с 2d 87 e1 00. Если байты идут как R, G, B, A, это
# голубой (45, 135, 255) — цвет молний; при B, G, R, A был бы оранжевый.
SCENE_LIGHTS = {'MwyActorFactoryFXLight': (45, 135, 255), 'MwyActorFactoryPointLightMovable': (45, 135, 225)}


def lin(hex_or_rgb):
    rgb = hex_or_rgb
    if isinstance(rgb, str):
        rgb = tuple(int(rgb.lstrip('#')[i:i + 2], 16) for i in (0, 2, 4))
    return (np.asarray(rgb, np.float64) / 255.0) ** 2.2


def srgb(linear):
    return tuple(int(round(255 * min(max(c, 0.0), 1.0) ** (1 / 2.2))) for c in linear)


def tint(target, lit, desaturate):
    """Оттенок, с которым освещённая часть зоны станет target. С обесцвечиванием текстура сначала серая."""
    base = lin(lit)
    if desaturate:
        base = np.full(3, base @ LUMA)
    return tuple(round(float(c), 4) for c in lin(target) / base) + (1.0,)


def lightning_rgb(skin):
    """Цвет молний с пиком 1, линейный: частицы, свечения и кромка складывают свет до гаммы. В sRGB-записи
    #ff1408 на экране выходил лососевым (9.12 искры (227, 102, 86))."""
    c = lin(skin.lightning)
    return tuple(float(x) for x in c / c.max())


def costume_plan(skin):
    """MIC -> {параметр: значение}. Оба слоя (PRIMARY и ALTERNATE) получают один оттенок, чтобы цвет не зависел
    от того, какой слой где лежит: в оригинале Option красит кимоно через ALTERNATE, а обмотки — через PRIMARY.

    Капюшон и шляпа — один материал RA_B1_Leather_MIC, но шляпу он не красит (см. Skin.hat): оттенок по капюшону.
    """
    def both(t):
        return {'PRIMARY_AlbedoTint': t, 'ALTERNATE_AlbedoTint': t}
    desat = {'PRIMARY_AlbedoTintDesaturate': 1.0, 'ALTERNATE_AlbedoTintDesaturate': 1.0}
    # У кимоно нет места на обесцвечивание; ткань почти белая, оттенок по каналам ложится и так.
    plan = {
        'RA_B1_Cloth1_MIC': both(tint(skin.main['kimono'], LIT['kimono'], False)),
        'RA_B1_Cloth1_AP_MIC': both(tint(skin.option['kimono'], LIT['kimono'], False)),
        # Обмотки целиком на PRIMARY: так их красит оригинальный Option.
        'RA_B1_Cloth2_MIC': {'PRIMARY_AlbedoTint': tint(skin.main['wraps'], LIT['wraps'], True),
                             'PRIMARY_AlbedoTintDesaturate': 1.0},
        'RA_B1_Cloth2_AP_MIC': {'PRIMARY_AlbedoTint': tint(skin.option['wraps'], LIT['wraps'], True),
                                'PRIMARY_AlbedoTintDesaturate': 1.0},
        'RA_B1_Cloth3_MIC': dict(both(tint(skin.band, LIT['band'], True)), **desat),
        'RA_B1_Leather_MIC': dict(both(tint(skin.hood, LIT['hood'], True)), **desat),
    }
    for mic, gain in skin.gain.items():
        for k, v in plan[mic].items():
            if k.endswith('AlbedoTint'):
                plan[mic][k] = tuple(round(c * g, 4) for c, g in zip(v[:3], gain)) + v[3:]
    return plan


def _new_param(pkg, name, value):
    prop = 'ScalarParameterValues' if isinstance(value, float) else 'VectorParameterValues'
    try:
        return mm.template_param(pkg, TINT_TEMPLATES, prop, name, value)
    except KeyError:
        # ALTERNATE_AlbedoTintDesaturate не задаёт ни один MIC пакета: берём элемент PRIMARY под этим именем.
        other = name.replace('ALTERNATE_', 'PRIMARY_')
        return mm.renamed_param(pkg, mm.template_param(pkg, TINT_TEMPLATES, prop, other, value), name)


def set_params(pkg, mic, values):
    """Задать параметры MIC: имеющиеся — на месте, недостающие — добавить за счёт скаляров по умолчанию."""
    have_v = _slots(pkg, mic, 'VectorParameterValues')
    have_s = _slots(pkg, mic, 'ScalarParameterValues')
    new = {}
    for name, value in values.items():
        if isinstance(value, float) and name in have_s:
            struct.pack_into('<f', pkg.data, have_s[name], value)
        elif not isinstance(value, float) and name in have_v:
            mm.COLOR.pack_into(pkg.data, have_v[name], *value)
        else:
            new[name] = _new_param(pkg, name, value)
    if new:
        scalars = mm.scalar_params(pkg, mic)
        drop = [k for k, v in scalars.items() if k in COSTUME_DEFAULTS and abs(v - COSTUME_DEFAULTS[k]) < 1e-6]
        mm.add_params(pkg, mic, new, drop)
    return sorted(new)


def _slots(pkg, mic, prop):
    try:
        return mm._param_slots(pkg, mic, prop)
    except KeyError:
        return {}


def vector_slots(pkg, exp):
    """Как mm._param_slots, но по самому экспорту: у глаз B два экспорта с одним именем."""
    for s in mm._tag_list(pkg, exp.offset)[0]:
        if s.name != 'VectorParameterValues':
            continue
        q, slots = s.value + 4, {}
        for _ in range(struct.unpack_from('<i', pkg.data, s.value)[0]):
            param = value = None
            for e in mm._tag_list(pkg, q)[0]:
                if e.name == 'ParameterName':
                    param = mm._name(pkg, e.value)
                elif e.name == 'ParameterValue':
                    value = e.value
                q = e.end
            q += 8
            slots[param] = value
        return slots
    return {}


def edge_color(skin):
    """Кромка вспышек тела: цвет молний той же силы, что у оригинала (пик 1.5), с подсветкой слабых каналов."""
    c = np.maximum(np.array(lightning_rgb(skin)), 0.06) * 1.7
    return tuple(round(float(x), 3) for x in c) + (0.0,)


def patch_edge_color(pkg, value):
    """FX_EdgeColor: значение по умолчанию в хвостах материалов и в выражениях-параметрах. Это не код шейдера:
    MITV его не задают, а правка хвоста перекрасила вспышки в игре (пробный скин raiden-colors-test-fx)."""
    names = {n: i for i, n in enumerate(pkg.names)}
    key = struct.pack('<iiii', names['FMaterialUniformExpressionVectorParameter'], 0, names['FX_EdgeColor'], 0)
    old = struct.pack('<4f', *EDGE_OLD)
    tails = exprs = 0
    for e in pkg.exports:
        if e.class_name == 'Material':
            start, end = mm._tag_list(pkg, e.offset)[1], e.offset + e.size
            blob = bytes(pkg.data[start:end])
            at = blob.find(key)
            while at >= 0:
                pos = start + at + 16
                if bytes(pkg.data[pos:pos + 16]) != old:
                    raise ValueError(f'{e.name}: FX_EdgeColor по умолчанию не {EDGE_OLD}')
                struct.pack_into('<4f', pkg.data, pos, *value)
                tails += 1
                at = blob.find(key, at + 1)
        elif e.class_name == 'MaterialExpressionVectorParameter':
            spans = {s.name: s for s in mm._tag_list(pkg, e.offset)[0]}
            if 'ParameterName' in spans and 'DefaultValue' in spans \
                    and mm._name(pkg, spans['ParameterName'].value) == 'FX_EdgeColor':
                struct.pack_into('<4f', pkg.data, spans['DefaultValue'].value, *value)
                exprs += 1
    return tails, exprs


def paint_char(pkg, skin):
    report = []
    for mic, values in costume_plan(skin).items():
        added = set_params(pkg, mic, values)
        report.append(f'{mic}: ' + ', '.join(f'{k}={v}' for k, v in values.items())
                      + (f' (добавлены {", ".join(added)})' if added else ''))
    if skin.edge:
        tails, exprs = patch_edge_color(pkg, edge_color(skin))
        report.append(f'FX_EdgeColor {edge_color(skin)}: хвостов {tails}, выражений {exprs}')
    else:
        report.append('FX_EdgeColor не тронут: кромка вспышек останется голубой')
    light = lightning_rgb(skin)
    for exp in pkg.exports:
        slot = vector_slots(pkg, exp).get('EmissiveColor') if exp.name in EYES else None
        if slot is None:
            continue
        old = mm.COLOR.unpack_from(pkg.data, slot)
        peak = max(old[:3]) or 1.0
        mm.COLOR.pack_into(pkg.data, slot, *(c * peak for c in light), old[3])
        report.append(f'{exp.name}.EmissiveColor: {tuple(round(x, 2) for x in old)} -> цвет молний той же силы')
    return report


def recolor_texture(pkg, name, hue):
    """Синие точки (BLUE, насыщенность выше 20 из 255) получают оттенок hue (0–255); яркость и альфа те же."""
    tex = mkx_texture.read_texture(pkg, name)
    img = mkx_texture.decode_mip(pkg, tex.mips[0])
    alpha = img.getchannel('A')
    hsv = np.asarray(img.convert('RGB').convert('HSV')).copy()
    h = hsv[..., 0].astype(int)
    blue = (h >= BLUE[0] * 255 // 360) & (h <= BLUE[1] * 255 // 360 + 1) & (hsv[..., 1] > 20)
    hsv[..., 0] = np.where(blue, hue, h)
    out = Image.fromarray(hsv, 'HSV').convert('RGB')
    out.putalpha(alpha)
    mkx_texture.replace_texture(pkg, name, out)
    return float(blue.mean())


def recolor_fx(pkg, skin, textures):
    """Все таблицы цвета частиц и их света, текстуры textures. Таблица или текстура, задевающая замороженные байты
    (mkx_hvs.is_frozen), остаётся как есть и попадает в отчёт."""
    light = lightning_rgb(skin)
    systems = sorted({e.name for e in pkg.exports if e.class_name == 'ParticleSystem'})
    fn = lambda c: mkx_particles.retint(c, BLUE, 0.1, light, 0.2)  # noqa: E731
    tables, kept, colors = 0, [], 0
    for system in systems:
        def skip(t, system=system):
            frozen = mkx_hvs.is_frozen(pkg, t.offset, t.offset + 4 * t.count)
            if frozen:
                kept.append(f'{system}.{t.module}')
            return frozen
        tables += len(mkx_particles.color_tables(pkg, system, lights=True))
        colors += mkx_particles.recolor_system(pkg, system, fn, lights=True, skip=skip)
    report = [f'частицы и их свет: {len(systems)} систем, {tables} таблиц, {colors} цветов']
    if kept:
        report.append(f'таблицы с замороженными байтами, остаются как в оригинале: {", ".join(kept)}')
    hue = int(round(Image.new('RGB', (1, 1), srgb(lin(skin.lightning))).convert('HSV').getpixel((0, 0))[0]))
    for t in textures:
        e = pkg.export(t)
        if mkx_hvs.is_frozen(pkg, e.offset, e.offset + e.size):
            report.append(f'текстура {t} задевает замороженные байты, не тронута')
            continue
        report.append(f'текстура {t}: синего {recolor_texture(pkg, t, hue):.0%}')
    return report


def patch_scene_lights(pkg, skin):
    """LightColor источников света сцен (SCENE_LIGHTS): цвет молний в sRGB с прежним максимумом канала, четвёртый
    байт как был. Порядок байт R, G, B, A — предположение."""
    rgb = tuple(int(skin.lightning.lstrip('#')[i:i + 2], 16) for i in (0, 2, 4))
    done = 0
    for e in pkg.exports:
        if e.class_name not in SCENE_LIGHTS:
            continue
        pos = next(p for name, _, p, size in mm._tags(pkg, e.offset) if name == 'LightColor' and size == 4)
        old = tuple(pkg.data[pos:pos + 3])
        if old != SCENE_LIGHTS[e.class_name]:
            raise ValueError(f'{e.name}: LightColor {old}, а не {SCENE_LIGHTS[e.class_name]}')
        peak = max(old)
        pkg.data[pos:pos + 3] = bytes(round(c * peak / max(rgb)) for c in rgb)
        done += 1
    return f'свет сцен рентгена: {done} источников, LightColor -> {skin.lightning} с прежней яркостью'


def paint_script(pkg, skin):
    report = recolor_fx(pkg, skin, TEXTURES)
    mic, param = HAT_GLOW
    old = mm.vector_params(pkg, mic)[param]
    peak = max(old[:3])
    mm.set_vector_param(pkg, mic, param, tuple(c * peak for c in lightning_rgb(skin)) + (old[3],))
    report.append(f'{mic}.{param}: {tuple(round(x, 2) for x in old)} -> цвет молний той же силы')
    if skin.scene_lights:
        report.append(patch_scene_lights(pkg, skin))
    return report


def paint_trait(pkg, skin):
    return recolor_fx(pkg, skin, TRAIT_TEXTURES)


PAINTERS = {'CHAR_Raiden_B': paint_char, 'Char_Raiden_B_ScriptAssets': paint_script,
            'TRAIT_Raiden1_ScriptAssets': paint_trait, 'TRAIT_Raiden2_ScriptAssets': paint_trait,
            'TRAIT_Raiden3_ScriptAssets': paint_trait}


def first_change(pkg):
    a, b = np.frombuffer(pkg._orig, np.uint8), np.frombuffer(bytes(pkg.data), np.uint8)
    diff = np.flatnonzero(a != b)
    return int(diff[0]) if len(diff) else None


def paint_package(src, dst, name, skin):
    """Пакет src (оригинал или пакет с экипировкой) -> dst того же размера. Замороженные байты не даст изменить
    Package.save, итог сверяет mkx_hvs.check в build."""
    pkg = Package.load(src)
    report = PAINTERS[name](pkg, skin)
    first, limit = first_change(pkg), mkx_hvs.editable_from(pkg)
    if first is None:
        raise ValueError(f'{name}: покраска ничего не изменила')
    a, b = np.frombuffer(pkg._orig[:limit], np.uint8), np.frombuffer(bytes(pkg.data[:limit]), np.uint8)
    checked = int(np.count_nonzero(a != b))
    pkg.save(dst, target_size=os.path.getsize(src))
    if os.path.getsize(dst) != os.path.getsize(src):
        raise ValueError(f'{name}: размер {os.path.getsize(dst)} вместо {os.path.getsize(src)}')
    if checked:
        return report + [f'первая правка {first:#x}; в проверяемой части (до {limit:#x}) изменено {checked} байт — '
                         f'пересжато без сдвига']
    return report + [f'первая правка {first:#x}, проверяемая часть (до {limit:#x}) не тронута']


def preview(skin, out_dir):
    """Временное превью: кадр из игры, перекрашенный как на листе выбора. Не снимок скина — переснять в игре."""
    if CONCEPTS not in sys.path:
        sys.path.insert(0, CONCEPTS)
    import paint_concepts as pc
    var = json.load(open(os.path.join(CONCEPTS, 'palette.json'), encoding='utf-8'))[skin.concept]
    raw = np.asarray(Image.open(pc.SRC).convert('RGB').crop(pc.CROP)).astype(np.float32)
    img = Image.fromarray(np.clip(pc.paint(raw, pc.zones(raw), var), 0, 255).astype(np.uint8))
    for side, file in (('L', 'preview.jpg'), ('R', 'preview_option.jpg')):
        x0, y0, x1, y1 = pc.FIG[side]
        box = make_preview.fit_box((x0 - pc.CROP[0], y0 - pc.CROP[1], x1 - pc.CROP[0], y1 - pc.CROP[1]), img.size)
        img.crop(box).resize(make_preview.SIZE, Image.LANCZOS).save(os.path.join(out_dir, file), 'JPEG', quality=90)


def build(skin, out_dir, bases=None):
    """Пункт переключателя: патчи от оригиналов backup/, skin.json и превью. bases — пакеты-основы (по умолчанию
    оригиналы; для скина поверх экипировки — её пакеты)."""
    os.makedirs(out_dir, exist_ok=True)
    packages, report = {}, {}
    for name in PAINTERS:
        orig_path = os.path.join(BACKUP, name + '.xxx')
        tmp = os.path.join(out_dir, name + '.xxx.tmp')
        report[name] = paint_package((bases or {}).get(name, orig_path), tmp, name, skin)
        orig, res = open(orig_path, 'rb').read(), open(tmp, 'rb').read()
        os.remove(tmp)
        mkx_hvs.check(orig, res, name)
        patch = skinpatch.make_patch(orig, res)
        if skinpatch.apply_patch(orig, patch) != res:
            raise ValueError(f'{name}: патч не воспроизводит пакет')
        with open(os.path.join(out_dir, name + '.patch'), 'wb') as f:
            f.write(patch)
        packages[name + '.xxx'] = {'size': len(orig), 'original_sha256': hashlib.sha256(orig).hexdigest(),
                                   'result_sha256': hashlib.sha256(res).hexdigest(), 'patch': name + '.patch'}
    preview(skin, out_dir)
    # Костюм B окно берёт из имени CHAR_Raiden_B.xxx, как у остальных пунктов Рейдена.
    meta = {'format': 1, 'id': skin.id, 'title': skin.title, 'hero_id': 'Raiden', 'hero_title': 'Рейден',
            'packages': packages}
    with open(os.path.join(out_dir, 'skin.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return meta, report


def variant(skin, edge=False, scene_lights=False, id_prefix=None):
    """Скин с ключами командной строки: id и название пункта говорят, что в нём включено."""
    title, sid = skin.title, skin.id
    if id_prefix:
        sid = sid.replace('raiden-colors-test', id_prefix, 1)
        title = title.replace(' (тест)', f' (тест, {id_prefix})')
    if edge:
        sid, title = sid + '-edge', title.replace(' (тест', ', с кромкой (тест')
    if scene_lights:
        sid, title = sid + '-lights', title.replace(' (тест', ', со светом сцен (тест')
    return dataclasses.replace(skin, id=sid, title=title, edge=skin.edge or edge,
                               scene_lights=skin.scene_lights or scene_lights)


def main():
    ap = argparse.ArgumentParser(description='Скины турнирного Рейдена: «Багровый монах» и «Лиловая буря»')
    ap.add_argument('out', help='папка, в неё лягут <id>/ обоих скинов')
    ap.add_argument('--skin', choices=sorted(SKINS), action='append', help='только этот скин (можно повторить)')
    ap.add_argument('--edge', action='store_true', help='красить и FX_EdgeColor; id получает суффикс -edge')
    ap.add_argument('--scene-lights', action='store_true',
                    help='красить свет сцен рентгена (порядок байт не проверен в игре); id получает суффикс -lights')
    ap.add_argument('--id-prefix', help='вместо raiden-colors-test в id пункта, например raiden-lightning-test')
    args = ap.parse_args()
    for key in args.skin or SKINS:
        skin = variant(SKINS[key], args.edge, args.scene_lights, args.id_prefix)
        meta, report = build(skin, os.path.join(args.out, skin.id))
        print(f'{skin.id}: шляпа остаётся соломенной (на листе {skin.hat}), кромка вспышек '
              f'{"своя" if skin.edge else "голубая"}, свет сцен {"свой" if skin.scene_lights else "голубой"}')
        for name, lines in report.items():
            print(' ', name)
            for line in lines:
                print('   ', line)


if __name__ == '__main__':
    main()
