"""Два скина турнирного Рейдена (CHAR_Raiden_B): «Багровый монах» с красными молниями и «Лиловая буря» с
молниями индиго. Цвета выбраны на листе skins/concepts/raiden-tournament/sheet_final.jpg (варианты final_1_red и
final_2_violet), у «Лиловой бури» потом заменены по кадрам из игры: каждый цвет — то, как освещённая часть зоны
выглядит на экране.

Покраска — функции пакет -> пакет того же размера (PAINTERS). Поэтому они лягут и поверх пакета с экипировкой:
сначала геометрия, потом краска. Так собирает пункты меню set1_skins.py; пункты отсюда — тестовые.

Что красится:
- CHAR_Raiden_B: оттенки кимоно, наплечников набора (солома, слой PRIMARY ткани кимоно; с Skin.pads_paint —
  краска пластин и канта прямо в атласе), обмоток, пояса с
  воротом, капюшона (основная окраска и Option), свечение глаз; кромка вспышек тела FX_EdgeColor — только с --edge, лёд в полосе по телу Вытеснителя — только с
  --grey-ice (серая текстура) или --red-ice (код шейдеров).
  Шляпа остаётся соломенной (см. Skin.hat);
- CHAR_Raiden_A, _C, _I — только с --edge, --grey-ice или --red-ice: та же кромка и тот же лёд. Наборы вспышек
  тела — объекты CHAR_Raiden_A, их копии лежат во всех костюмах, и игра берёт не копию из B: 10.12 правка только
  в B в игре не была видна, правка всех копий перекрасила призрак телепорта и полосу (docs/skin-pitfalls.md).
  Пока пункт стоит, вспышки такие у Рейдена в любом костюме;
- Char_Raiden_B_ScriptAssets: частицы молний и их свет, цветные текстуры молний, свечение шляпы третьей вариации;
  свет сцен рентгена (LightColor у MwyActorFactoryFXLight и MwyActorFactoryPointLightMovable) — только с
  --scene-lights;
- TRAIT_Raiden1/2/3_ScriptAssets: частицы и текстуры эффектов, которых нет в пакете костюма (искры у рук
  «Бога грома», молнии на теле и телепорты Вытеснителя, ловушка «Повелителя бурь»). Эти пакеты общие для всех
  костюмов Рейдена;
- UI_PS_RAIDEN_SCRIPTASSETS: экран выбора бойца. Свои копии частиц (шар молний «Бога грома», заряд рук, искры,
  руны шляпы), тех же текстур молний и свечения шляпы третьей вариации: боевые пакеты экран выбора не берёт,
  10.12 со скином молнии там остались синими. Пакет тоже общий для всех костюмов.

Игра при запуске сверяет хеш начала каждого пакета (mkx_hvs). Package.save сохраняет сжатую длину блоков в
проверяемой части и дословно оставляет команды LZO в окнах хеша, поэтому частицы и текстуры красятся во всех
трёх TRAIT-пакетах. Нельзя менять только замороженные байты (mkx_hvs.frozen_ranges): таблица цвета или текстура,
которая их задевает, пропускается и попадает в отчёт. Итог сверяет mkx_hvs.check.

Запуск из корня репозитория (оригиналы пакетов — в tools/backup/):
    .venv/bin/python heroes/raiden/paint_raiden_tournament.py tools/out [--skin crimson] [--edge]
        [--grey-ice | --red-ice] [--scene-lights] [--id-prefix ...]
"""
import argparse
import dataclasses
import functools
import hashlib
import json
import os
import struct
import sys
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.abspath(os.path.join(HERE, '..', '..', 'tools'))
sys.path.insert(0, TOOLS)

import make_preview  # noqa: E402
import mkx_dxbc  # noqa: E402
import mkx_hvs  # noqa: E402
import mkx_material as mm  # noqa: E402
import mkx_particles  # noqa: E402
import mkx_shadermap  # noqa: E402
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
       'hood': (67, 73, 82),
       # Наплечников на кадре нет: краска пластин в атласе (gear_pads.NAVY), как и цель Skin.pads — краска жгута.
       # Обе под одним светом, поэтому оттенок по ним даёт наплечникам вид жгута.
       'pads': (36, 44, 64)}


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
    # Кромка вспышек тела FX_EdgeColor живёт в хвостах скомпилированных материалов, в игре видна только вместе с
    # копиями в CHAR_Raiden_A, _C, _I (10.12). По умолчанию выключена, пока пункты с кромкой тестовые.
    edge: bool = False
    # Свет сцен рентгена (SCENE_LIGHTS). Порядок байт FColor выведен из пакета, в игре не проверен; по умолчанию
    # выключен.
    scene_lights: bool = False
    # Лёд в полосе по телу Вытеснителя (ICE) заменить серой текстурой; в игре не проверено, по умолчанию выключено.
    grey_ice: bool = False
    # Лёд красить кодом шейдеров (redden_ice) в цвет кромки; нужен edge. 10.12 вместе с копиями полоса в игре
    # стала красной.
    red_ice: bool = False
    # MIC -> поправка оттенка по каналам по кадру из игры, где модель промахнулась.
    gain: dict = dataclasses.field(default_factory=dict)
    # Наплечники набора (heroes/raiden/research/raiden-gear/gear_pads.py): под ними Pmsk.B = 0, и их красит слой
    # PRIMARY у RA_B1_Cloth1. Решение пользователя 10.12.2026 — солома жгута: средний DIFF гребней жгута.
    pads: str = '#484126'
    # Наплечники краской атласа вместо оттенка (repaint_pads): (пластины, кант со стежками) — вид освещённых частей
    # на кадре 17, как на листе build/concepts/violet-pads-combos.jpg. Атлас общий, у второго игрока они те же.
    pads_paint: tuple = None
    # Только второй игрок. option_pads — вид пластин на кадре 17: оттенок с обесцвечиванием поверх pads_paint, поэтому
    # кант выходит того же тона, светлее пластин. option_belt — краска гребней жгута (у соломы ROPE): жгут переезжает
    # на материал обмоток, у которого есть _AP_ (split_belt).
    option_pads: str = None
    option_belt: str = None


SKINS = {
    'crimson': Skin('raiden-colors-test-crimson', 'Багровый монах (тест)', '#ff1408',
                    {'kimono': '#641d1f', 'wraps': '#201c1e'}, {'kimono': '#38383a', 'wraps': '#ceb7a3'},
                    '#161616', '#2d261f', '#1c1a1a', 'final_1_red',
                    # При оттенке около 25 модель врёт: 9.12 обмотки вышли (245, 239, 230) вместо (206, 183, 163).
                    gain={'RA_B1_Cloth2_AP_MIC': (0.68, 0.56, 0.47)}),
    # Решение пользователя 10.12.2026 по кадрам из игры: молнии индиго, обмотки «Молнии, глубокие» (оттенок молний
    # на кадре #5538c4, в 0,22 его света), пояс и кант прежние лиловые; у второго игрока кимоно «Полночь», наручи и
    # поножи чёрные. Прежние цвета (на листе final_2_violet): молнии #c020ff, обмотки #541f7e, затем «Ночное индиго»
    # #262c6e; Option — кимоно #88868f, обмотки #3b1354. Наплечники — «Ночь + молния» (решение 11.12.2026 по пробе в
    # игре): пластины тёмные, кант и стежки цвета молний на кадре; до того солома жгута. Пояс и наплечники второго
    # игрока — «Аметист» (решение 14.12.2026 по пробе в игре); у первого пояс — солома.
    'violet': Skin('raiden-colors-test-violet', 'Лиловая буря (тест)', '#5a18ff',
                   {'kimono': '#29282f', 'wraps': '#2b1c62'}, {'kimono': '#1c2648', 'wraps': '#1c1c22'},
                   '#3c1458', '#39303c', '#1c1a20', 'final_2_violet', pads_paint=('#26252c', '#5538c4'),
                   option_pads='#302545', option_belt='#322154'),
}

# Скаляры, которые MIC костюма задают равными умолчанию CHAR_Costume_MAT (Startup.xxx, все 20 копий; промежуточный
# CHAR_Costume_MIC переопределяет только SWEAT_RateMultiply). Их можно убрать ради места: вид не изменится.
COSTUME_DEFAULTS = {'PRIMARY_DetailNormal_Blend': 1.0, 'PRIMARY_Roughness': 0.55, 'PRIMARY_Specularity': 0.2,
                    'ALTERNATE_DetailNormal_Blend': 1.0, 'ALTERNATE_DetailNormal_Tiling': 50.0,
                    'ALTERNATE_Roughness': 0.5, 'ALTERNATE_Specularity': 0.5, 'ALTERNATE_Metallic': 0.0,
                    'ALTERNATE_SpecularTint': 0.0}
TINT_TEMPLATES = ['RA_B1_Cloth2_AP_MIC', 'RA_B1_Cloth1_AP_MIC']
# Скаляры не по умолчанию, которые всё же можно убрать ради места. У RA_B1_Cloth1 слой PRIMARY лежит только под
# наплечниками набора и наполовину на полоске со швом сзади на пятках (B = 126): без скаляра рисунок ткани на них
# мельче, 50 повторов детальной нормали вместо 60. Иначе обесцвечивание наплечников не помещается.
ROOM = {'RA_B1_Cloth1_MIC': ('PRIMARY_DetailNormal_Tiling',)}

EDGE_OLD = (0.75, 1.25, 1.5, 0.0)
# Пакеты других костюмов с копиями наборов вспышек тела (см. начало файла).
COPIES = ('CHAR_Raiden_A', 'CHAR_Raiden_C', 'CHAR_Raiden_I')
# Призрак телепорта Вытеснителя — набор BaseMaterials_LightningPhase: FX_EdgeColor × маска молнии × LightningValue,
# его красит одна кромка. Полоса, которая пробегает по телу, — BaseMaterials_TraitWipe: к ней прибавлена общая голубая
# текстура льда без оттенка, в шейдере (лёд + альбедо + френель) × альфа льда × маска полосы. Красной текстуры
# среди импортов нет; --grey-ice меняет лёд на серую CHAR_Grey, --red-ice умножает его на кромку кодом шейдера.
ICE = ('MaterialLibraries.CHAR_MaterialLibrary.EffectTextures.CHAR_Frozen_Diff',
       'MaterialLibraries.CHAR_MaterialLibrary.Textures.CHAR_Grey')
TRAIT_WIPE = 'BaseMaterials_TraitWipe'
# Шейдеры набора берут лёд с тайлингом 6: координаты выборки — компоненты, которые mul с непосредственным операндом
# умножил на 6 (l(6,6,0,0), l(0,0,6,6), l(10,10,6,6), l(25,25,6,6), l(0,6,6,0)). Шейдеры берутся по карте шейдеров
# восьми материалов набора у B (Costume, EyesMouth, GlowPanner, Skin, Metal, MetalGlow, волосы): поиск по образцу
# 10.12 нашёл 8 из 28. В копиях те же карты под теми же GUID; у A в наборе есть девятый материал, его не трогаем.
SIX = struct.unpack('<I', struct.pack('<f', 6.0))[0]
ICE_SHADER_COUNT = 28
POW_BAND = struct.unpack('<I', struct.pack('<f', 500.0))
OP_ADD, OP_MUL, OP_EXP, OP_SAMPLE = 0x00, 0x38, 0x19, 0x45
# Управление потоком в DXBC структурное, без смещений: вставка инструкций его не ломает. Значение регистра в точке
# выборки — последняя запись в него по порядку инструкций, если сама точка вне блоков, а законченные блоки между
# (циклы по источникам света) просматриваются насквозь. Поэтому тайлинг, выборка и альфа льда должны быть на нулевой
# глубине, а между ними — без ret, retc, call, callc, label.
OPENS, CLOSES = {0x1F, 0x30, 0x4C}, {0x15, 0x16, 0x17}  # if, loop, switch / endif, endloop, endswitch
EXITS = {0x09, 0x0A, 0x2C, 0x3E, 0x3F}
TWO_DESTS = {0x26, 0x4D, 0x4E, 0x51}  # imul, sincos, udiv, umul


def _is_declaration(op):
    return op == mkx_dxbc.OPCODE_CUSTOMDATA or 0x58 <= op <= 0x6A or 0x93 <= op <= 0xA6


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
        rgb = _rgb(rgb)
    return (np.asarray(rgb, np.float64) / 255.0) ** 2.2


def _rgb(h):
    return tuple(int(h.lstrip('#')[i:i + 2], 16) for i in (0, 2, 4))


def srgb(linear):
    return tuple(int(round(255 * min(max(c, 0.0), 1.0) ** (1 / 2.2))) for c in linear)


# Кадр 17 (скриншот пользователя 10.12.2026, «Лиловая буря»): освещённая пластина наплечника (81, 74, 44) при
# альбедо lin('#484126') — оттенок соломы с обесцвечиванием по краске пластины (gear_pads.NAVY = LIT['pads']).
# Отношение яркостей — свет этого места кадра, им вид на кадре переводится в альбедо. Светлый кант (230, 218, 136)
# для этого не годится: его сжимает тональная кривая.
PADS_SCREEN = (81, 74, 44)
PADS_ALBEDO = '#484126'
PADS_CORE = 100      # Pmsk.B ядра наплечников (там 0); полоска шва на пятках — 126
PADS_NEAR = 3        # точек от ядра: край наплечника, где B уже между 100 и 255
PADS_BLEED = 8       # разгон краски в пустое место атласа, как у экипировки (gear_pads.BLEED_PX)
# Обесцвечивание CHAR_Costume_MAT: веса яркости из кода шейдера, по линейному цвету. Подобранные в игре оттенки
# считаны с LUMA, менять их нельзя: изменится вид готовых расцветок.
SHADER_LUMA = np.array((0.3, 0.59, 0.11))
ROPE = '#484126'     # средний DIFF гребней жгута; на кадре 19 у второго игрока они (116, 111, 86)
BELT_SLOT = 3        # слот материала и секция пояса: жгут, ворот, кант фартука
# Слой PRIMARY у RA_B1_Cloth3_MIC — его видно на поясе и вороте (Pmsk.A = 0). Этими значениями split_belt заполняет
# слой ALTERNATE материала обмоток, свободный: у обмоток A = 0 и B = 0.
BELT_LAYER = {'DetailNormal_Tiling': 50.0, 'Roughness': 0.6, 'Specularity': 0.3, 'Subsurface': 1.0,
              'Metallic': 0.0, 'DetailAO_Blend': 0.25, 'SpecularTint': 0.75}
WRAPS_MICS = ('RA_B1_Cloth2_MIC', 'RA_B1_Cloth2_AP_MIC')
WARM = 20            # кант и стежки экипировки — солома: R > B + WARM, пластины синие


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


def pads_light():
    return float(lin(PADS_SCREEN) @ LUMA / (lin(PADS_ALBEDO) @ LUMA))


def pads_paint_rgb(rgb, plate, kant):
    """Новая краска точек наплечника: rgb — [k, 3] краска атласа (синие пластины, соломенный кант и стежки
    экипировки), plate и kant — альбедо пластины и канта, линейные. Доля канта в точке — по цветности между медианой
    тёплых точек (кант) и остальных (пластины); тени, швы и рисунок ткани — отношением яркости точки к яркости той же
    смеси медиан."""
    rgb = np.asarray(rgb, 'f8')
    warm = rgb[:, 0] > rgb[:, 2] + WARM
    if warm.all() or not warm.any():
        raise ValueError('у наплечника нет либо канта, либо пластин: точки не делятся по цвету')
    ref = np.stack([np.median(rgb[~warm], 0), np.median(rgb[warm], 0)])
    chroma = lambda x: x / np.maximum(x.sum(-1, keepdims=True), 1e-6)  # noqa: E731
    d = chroma(ref[1]) - chroma(ref[0])
    w = np.clip((chroma(rgb) - chroma(ref[0])) @ d / (d @ d), 0, 1)[:, None]
    lum = lin(ref) @ LUMA
    shade = (lin(rgb) @ LUMA)[:, None] / ((1 - w) * lum[0] + w * lum[1])
    out = shade * ((1 - w) * np.asarray(plate) + w * np.asarray(kant))
    return np.round(np.clip(out, 0, 1) ** (1 / 2.2) * 255).astype('u1')


def _gear_lib():
    gear = os.path.join(HERE, 'research', 'raiden-gear')
    if gear not in sys.path:
        sys.path.insert(0, gear)
    import gear_lib
    return gear_lib


def repaint_pads(pkg, paint):
    """Пластины и кант наплечников набора в Raiden_B_DIFF (Skin.pads_paint), пакет с экипировкой. Наплечник —
    точки секции ткани кимоно со слоем PRIMARY (Pmsk.B < 255) не дальше PADS_NEAR от ядра (B < PADS_CORE): полоска
    шва на пятках (B = 126) так не попадает. Краска разгоняется в пустое место атласа, как у экипировки, иначе на
    дальних мипах у края проступит прежняя солома."""
    gl = _gear_lib()
    diff, pmsk = 'Raiden_B_DIFF', 'Raiden_B_Pmsk'
    tex = gl.read_textures(pkg, [diff, pmsk])
    a = np.asarray(tex[diff].convert('RGBA')).copy()
    b = np.asarray(tex[pmsk].convert('RGBA'))[..., 2]
    if b.shape != a.shape[:2]:
        raise ValueError(f'{pmsk} {b.shape}, а {diff} {a.shape[:2]}')
    body, hat = gl.Edit.load(pkg, gl.BODY), gl.Edit.load(pkg, gl.HAT)
    size = a.shape[0]
    sec = gl.texel_mask(body.UV[:, :2], body.tris[gl.section_rows(body, 0)], size)
    # Раскрытие убирает одиночные точки с низким B на краях островов: у оригинала их две (B 61 и 93).
    core = Image.fromarray((sec & (b < PADS_CORE)).astype('u1') * 255)
    core = np.asarray(core.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))) > 0
    if not core.any():
        raise ValueError('в пакете нет наплечников набора (Pmsk.B < 100 в ткани кимоно): красить нечего')
    near = Image.fromarray(core.astype('u1') * 255).filter(ImageFilter.MaxFilter(2 * PADS_NEAR + 1))
    near = np.asarray(near) > 0
    mask = sec & (b < 255) & near
    plate, kant = (lin(h) / pads_light() for h in paint)
    a[mask, :3] = pads_paint_rgb(a[mask, :3], plate, kant)
    rows = np.concatenate([gl.section_rows(body, i) for i in range(5)])   # секции на Raiden_B_DIFF
    covered = gl.texel_mask(body.UV[:, :2], body.tris[rows], size) | gl.texel_mask(hat.UV[:, :2], hat.tris, size)
    ao = a[..., 3].copy()
    full = gl.bleed(a, mask, covered, PADS_BLEED)
    a[..., 3] = ao          # в альфе затенение: разгон усреднил бы его, а краска его не меняет
    blocks = gl.write_textures(pkg, {diff: Image.fromarray(a)})[diff]
    return (f'{diff}: наплечники — пластины {paint[0]}, кант и стежки {paint[1]} (вид на кадре 17), альбедо '
            f'{srgb(plate)} и {srgb(kant)}; точек {int(mask.sum())}, с разгоном {int(full.sum())}, блоков BC7 {blocks}')


def costume_layers(rgb, b, primary, alternate, desaturate):
    """Альбедо ткани CHAR_Costume_MAT, как в его пиксельном шейдере: rgb — [..., 3] линейная краска атласа, b —
    Pmsk.B 0..1, оттенки и обесцвечивание (PRIMARY, ALTERNATE). B = 0 — оттенок PRIMARY, 0,5 — краска атласа без
    оттенка, 1 — ALTERNATE."""
    rgb, b = np.asarray(rgb, 'f8'), np.asarray(b, 'f8')[..., None]
    grey = (rgb @ SHADER_LUMA)[..., None]
    first, second = ((rgb + d * (grey - rgb)) * np.asarray(t[:3]) for t, d in zip((primary, alternate), desaturate))
    out = first + np.clip(2 * b, 0, 1) * (rgb - first)
    return out + np.clip(2 * b - 1, 0, 1) * (second - out)


def _from_srgb(v):
    v = np.asarray(v, 'f8') / 255
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def _to_srgb(v):
    v = np.clip(v, 0, 1)
    return np.round(255 * np.where(v <= 0.0031308, v * 12.92, 1.055 * v ** (1 / 2.4) - 0.055)).astype('u1')


def belt_parts(body, b):
    """(жгут, остальное) — маски точек секции пояса. Делятся острова развёртки: под жгутом Pmsk.B около 126, под
    воротом и кантом — у краёв шкалы."""
    gl = _gear_lib()
    uv, tris, size = body.UV[:, :2], body.tris[gl.section_rows(body, BELT_SLOT)], b.shape[0]
    root = {}

    def find(v):
        while root.setdefault(v, v) != v:
            v = root[v]
        return v
    for t in tris.tolist():
        for v in t[1:]:
            root[find(v)] = find(t[0])
    island = np.array([find(t[0]) for t in tris.tolist()])
    parts = [np.zeros_like(b, bool), np.zeros_like(b, bool)]
    for i in np.unique(island):
        m = gl.texel_mask(uv, tris[island == i], size)
        share = ((b[m] > 110) & (b[m] < 145)).mean()
        if 0.1 < share < 0.9:
            raise ValueError(f'остров пояса из {int((island == i).sum())} треугольников: жгут это или ворот, по '
                             f'Pmsk.B не понять ({share:.0%} точек около 126)')
        parts[0 if share > 0.5 else 1] |= m
    if not parts[0].any() or (parts[0] & parts[1]).any():
        raise ValueError('в секции пояса нет жгута набора или он делит точки атласа с воротом')
    return parts


def split_belt(pkg):
    """Пояс, который красится у второго игрока отдельно (Skin.option_belt), пакет с экипировкой. У
    RA_B1_Cloth3_MIC нет _AP_-копии, поэтому в слот пояса ставится материал обмоток RA_B1_Cloth2_MIC: один материал
    в двух слотах есть и у игры (Scorpion_P, JaxJr_O). Его слой ALTERNATE костюм уже получил от costume_plan:
    параметры слоя PRIMARY прежнего материала и оттенок жгута у _AP_.

    Жгут: B = 255 — оттенок ALTERNATE, у основной окраски он 1. Ворот и кант: B = 128 — краска атласа без оттенка, а
    прежний оттенок переносится в саму краску. A = 255 у обоих — слой ALTERNATE блеска и рисунка ткани.

    В блоках BC7, где рядом чужие детали (кимоно), у ворота B = 255 и A = 0, как у кимоно: краска кимоно белая, и B меньше 255,
    затёкший из общего блока, дал бы на нём светлые точки. У второго игрока такая кромка получает оттенок жгута, но с
    обесцвечиванием по тёмной краске ворота выходит тёмной."""
    gl = _gear_lib()
    old = 'RA_B1_Cloth3_MIC'
    tints, scalars = mm.vector_params(pkg, old), mm.scalar_params(pkg, old)
    diff, pmsk = 'Raiden_B_DIFF', 'Raiden_B_Pmsk'
    tex = gl.read_textures(pkg, [diff, pmsk])
    a, p = (np.asarray(tex[n].convert('RGBA')).copy() for n in (diff, pmsk))
    body, hat = gl.Edit.load(pkg, gl.BODY), gl.Edit.load(pkg, gl.HAT)
    size = a.shape[0]
    rope, rest = belt_parts(body, p[..., 2])
    belt = rope | rest
    others = np.concatenate([gl.section_rows(body, i) for i in range(5) if i != BELT_SLOT])
    others = gl.texel_mask(body.UV[:, :2], body.tris[others], size) | gl.texel_mask(hat.UV[:, :2], hat.tris, size)
    if (belt & others).any():
        raise ValueError(f'{int((belt & others).sum())} точек пояса общие с другими деталями: перекрасятся и они')

    a[rest, :3] = _to_srgb(costume_layers(
        _from_srgb(a[rest, :3]), p[rest, 2] / 255, tints['PRIMARY_AlbedoTint'], tints['ALTERNATE_AlbedoTint'],
        (scalars['PRIMARY_AlbedoTintDesaturate'], scalars['ALTERNATE_AlbedoTintDesaturate'])))

    def blocks_of(m):
        return np.kron(gl.pool_mask(m, size // 4), np.ones((4, 4), bool)) > 0
    shared = blocks_of(others)
    p[rope, 2], p[rest, 2] = 255, 128
    p[belt, 3] = 255
    for img, painted in ((a, rest), (p, belt)):
        old_img = img.copy()
        gl.bleed(img, painted, others | belt, PADS_BLEED)
        img[shared & ~belt] = old_img[shared & ~belt]
        if img is a:
            img[..., 3] = old_img[..., 3]       # в альфе затенение: разгон усреднил бы его
    # И пустые точки этих блоков: с одним B на весь блок сжатие хранит его без потерь.
    edge = shared & blocks_of(rest) & ~others
    p[edge, 2], p[edge, 3] = 255, 0
    blocks = gl.write_textures(pkg, {diff: Image.fromarray(a), pmsk: Image.fromarray(p)})

    weave = mm._param_slots(pkg, old, 'TextureParameterValues')['PRIMARY_DetailNormalMap']
    weave = struct.unpack_from('<i', pkg.data, weave)[0]
    for mic in WRAPS_MICS:
        at = mm._param_slots(pkg, mic, 'TextureParameterValues')['ALTERNATE_DetailNormalMap']
        was = struct.unpack_from('<i', pkg.data, at)[0]
        struct.pack_into('<i', pkg.data, at, weave)
        for slot in mm._ref_slots(pkg, mic, 'ReferencedTextures'):
            if struct.unpack_from('<i', pkg.data, slot)[0] == was:
                struct.pack_into('<i', pkg.data, slot, weave)
    materials = next(t for t in body.mesh.tags if t.name == 'Materials')
    at = materials.value + 4 + 4 * BELT_SLOT
    if struct.unpack_from('<i', pkg.data, at)[0] != mm.object_ref(pkg, old):
        raise ValueError(f'в слоте {BELT_SLOT} меша не {old}')
    struct.pack_into('<i', pkg.data, at, mm.object_ref(pkg, WRAPS_MICS[0]))
    return (f'пояс на {WRAPS_MICS[0]}: точек жгута {int(rope.sum())}, ворота и канта {int(rest.sum())}; '
            f'блоков BC7 {blocks}')


def costume_plan(skin):
    """MIC -> {параметр: значение}.

    У ткани RA_B1_Cloth1 слой выбирает Pmsk.B (проба 10.12.2026): кимоно (B = 255) красит ALTERNATE, наплечники
    набора (B = 0) — PRIMARY. У пояса и капюшона слои по B не разобраны: оба слоя получают один оттенок, чтобы цвет
    не зависел от того, какой слой где лежит.

    Капюшон и шляпа — один материал RA_B1_Leather_MIC, но шляпу он не красит (см. Skin.hat): оттенок по капюшону.
    """
    def both(t):
        return {'PRIMARY_AlbedoTint': t, 'ALTERNATE_AlbedoTint': t}
    desat = {'PRIMARY_AlbedoTintDesaturate': 1.0, 'ALTERNATE_AlbedoTintDesaturate': 1.0}
    # Наплечники в атласе синие: солома ложится только с обесцвечиванием, светлый кант выходит светлой соломой.
    # Кимоно — без него: ткань почти белая, оттенок по каналам ложится и так.
    pads = {'PRIMARY_AlbedoTint': tint(skin.pads, LIT['pads'], True), 'PRIMARY_AlbedoTintDesaturate': 1.0}
    if skin.pads_paint:
        # Краска уже в атласе (repaint_pads): слой отдаёт её как есть.
        pads = {'PRIMARY_AlbedoTint': (1.0, 1.0, 1.0, 1.0), 'PRIMARY_AlbedoTintDesaturate': 0.0}
    plan = {
        'RA_B1_Cloth1_MIC': dict(pads, ALTERNATE_AlbedoTint=tint(skin.main['kimono'], LIT['kimono'], False)),
        'RA_B1_Cloth1_AP_MIC': dict(pads, ALTERNATE_AlbedoTint=tint(skin.option['kimono'], LIT['kimono'], False)),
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
    if skin.option_pads:
        if not skin.pads_paint:
            raise ValueError(f'{skin.id}: option_pads — оттенок поверх pads_paint, без неё краски в атласе нет')
        grey = float(lin(skin.pads_paint[0]) @ SHADER_LUMA)
        plan['RA_B1_Cloth1_AP_MIC'].update(
            PRIMARY_AlbedoTint=tuple(round(float(c), 4) for c in lin(skin.option_pads) / grey) + (1.0,),
            PRIMARY_AlbedoTintDesaturate=1.0)
    if skin.option_belt:
        layer = {f'ALTERNATE_{k}': v for k, v in BELT_LAYER.items()}
        plan['RA_B1_Cloth2_MIC'].update(layer, ALTERNATE_Detail_Tint=(1.0, 1.0, 1.0, 1.0))
        rope = float(lin(ROPE) @ SHADER_LUMA)
        plan['RA_B1_Cloth2_AP_MIC'].update(
            layer, ALTERNATE_AlbedoTint=tuple(round(float(c), 4) for c in lin(skin.option_belt) / rope) + (1.0,),
            ALTERNATE_AlbedoTintDesaturate=1.0)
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
    """Задать параметры MIC: имеющиеся — на месте, недостающие — добавить за счёт скаляров по умолчанию и ROOM."""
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
        drop = [k for k, v in scalars.items()
                if k in ROOM.get(mic, ()) or k in COSTUME_DEFAULTS and abs(v - COSTUME_DEFAULTS[k]) < 1e-6]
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
    """FX_EdgeColor: значение по умолчанию в хвостах материалов и в выражениях-параметрах. Это не код шейдера, и
    MITV его не задают. В игре правка видна, только если она есть и в копиях (COPIES): 10.12 кромка одного B
    оставила призрак телепорта бело-голубым."""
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


def touches_effects(skin):
    return skin.edge or skin.grey_ice or skin.red_ice


def paint_effects(pkg, skin):
    """Кромка и лёд наборов вспышек тела — в B и во всех копиях (COPIES) одинаково. Замороженные шейдеры льда
    пропускаются и попадают в отчёт; в B их нет, paint_char это проверяет."""
    report, frozen = [], []
    if skin.edge:
        tails, exprs = patch_edge_color(pkg, edge_color(skin))
        report.append(f'FX_EdgeColor {edge_color(skin)}: хвостов {tails}, выражений {exprs}')
    else:
        report.append('FX_EdgeColor не тронут: кромка вспышек останется голубой')
    if skin.grey_ice and skin.red_ice:
        raise ValueError(f'{skin.id}: лёд либо серый, либо красный')
    if skin.grey_ice:
        tails, refs = mm.retarget_texture(pkg, *(mm.import_ref(pkg, path) for path in ICE))
        report.append(f'лёд полосы CHAR_Frozen_Diff -> CHAR_Grey: хвостов {tails}, ReferencedTextures {refs}')
    if skin.red_ice:
        if not skin.edge:
            raise ValueError(f'{skin.id}: красный лёд берёт цвет у FX_EdgeColor, без edge он будет голубым')
        shaders, frozen = redden_ice(pkg)
        report.append(f'лёд полосы × FX_EdgeColor в коде {len(shaders)} шейдеров: '
                      + ', '.join(f'{cache}@{offset:#x} cb0[{edge}]' for cache, offset, edge in shaders))
        if frozen:
            report.append('шейдеры льда с замороженными байтами, лёд в них голубой: '
                          + ', '.join(f'{cache}@{offset:#x}' for cache, offset in frozen))
    return report, frozen


def paint_copy(pkg, skin):
    return paint_effects(pkg, skin)[0]


def paint_char(pkg, skin):
    report = []
    for mic, values in costume_plan(skin).items():
        added = set_params(pkg, mic, values)
        report.append(f'{mic}: ' + ', '.join(f'{k}={v}' for k, v in values.items())
                      + (f' (добавлены {", ".join(added)})' if added else ''))
    if skin.pads_paint:
        report.append(repaint_pads(pkg, skin.pads_paint))
    if skin.option_belt:
        report.append(split_belt(pkg))
    effects, frozen = paint_effects(pkg, skin)
    if frozen:
        raise ValueError(f'шейдеры льда задевают замороженные байты: {frozen}')
    report += effects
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


def _cb_operand(lanes, index):
    """cb0[index] со swizzle, который раскладывает .xyz по записываемым компонентам: для .yzw — .xxyz."""
    swizzle = [0] * 4
    for i, lane in enumerate(lanes):
        swizzle[lane] = i
    bits = sum(c << (2 * lane) for lane, c in enumerate(swizzle))
    return [2 | 1 << 2 | bits << 4 | 8 << 12 | 2 << 20, 0, index]


def _dests(w):
    ops = mkx_dxbc.operands(w)
    return [o for o in ops[:2 if w[0] & 0x7ff in TWO_DESTS else 1] if o.comps == 4 and o.mode == 0]


def _writes(w, reg, lanes):
    return any(d.type == 0 and d.index == reg and any(d.select >> c & 1 for c in lanes) for d in _dests(w))


def _ice_samples(ins):
    """(тайлинг, выборка) — индексы выборок, чьи координаты (первые две компоненты swizzle) пришли из умножения
    на 6, и этого умножения."""
    found = []
    for k, w in enumerate(ins):
        if w[0] & 0x7ff != OP_SAMPLE:
            continue
        uv = mkx_dxbc.operands(w)[1]
        if uv.type != 0 or uv.mode != 1:
            continue
        lanes = [uv.select & 3, uv.select >> 2 & 3]
        for j in range(k - 1, -1, -1):
            if _is_declaration(ins[j][0] & 0x7ff):
                break
            if _writes(ins[j], uv.index, lanes):
                if ins[j][0] & 0x7ff == OP_MUL and any(
                        op.type == 4 and op.comps == 4 and all(op.values[c] == SIX for c in lanes)
                        for op in mkx_dxbc.operands(ins[j])[1:]):
                    found.append((j, k))
                break
    return found


def _edge_index(ins):
    """FX_EdgeColor: cb0[s + 2] за FX_EffectStart и FX_EffectPanner (add rW.w, cb0[s].z, cb0[s + 1].z); сверяется с
    полосой кромки (степень 500, exp, умножение на cb0)."""
    starts = set()
    for w in ins:
        if w[0] & 0x7ff == OP_ADD:
            ops = mkx_dxbc.operands(w)
            cbs = [op for op in ops[1:] if op.type == 8 and op.mode == 2 and op.select == 2]
            if len(cbs) == 2 and cbs[1].index[1] == cbs[0].index[1] + 1:
                starts.add(cbs[0].index[1] + 2)
    bands = set()
    for k in range(len(ins) - 2):
        if ins[k][0] & 0x7ff == OP_MUL and any(op.values == POW_BAND for op in mkx_dxbc.operands(ins[k])) \
                and ins[k + 1][0] & 0x7ff == OP_EXP and ins[k + 2][0] & 0x7ff == OP_MUL:
            bands.update(op.index[1] for op in mkx_dxbc.operands(ins[k + 2]) if op.type == 8)
    if len(starts) != 1 or starts != bands:
        raise ValueError(f'кромка по старту полосы {sorted(starts)}, по степени 500 {sorted(bands)}')
    return starts.pop()


def _redden_ice_program(ins):
    """Вставка `mul rA.mask, rA, cb0[кромка]` сразу за умножением льда на его альфу. Возвращает индекс кромки."""
    samples = _ice_samples(ins)
    if len(samples) != 1:
        raise ValueError(f'выборок с тайлингом 6: {len(samples)}, ожидалась одна')
    tiling, sample = samples[0]
    ice = mkx_dxbc.operands(ins[sample])[0]
    alpha = None
    for k in range(sample + 1, len(ins)):
        if ins[k][0] & 0x7ff == OP_MUL:
            ops = mkx_dxbc.operands(ins[k])
            if ops[1].type == 0 and ops[1].index == ice.index and ops[1].mode == 1 and ops[1].select == 0xff \
                    and ops[2].type == 0 and ops[2].index == ops[0].index:
                alpha = k
                break
        if _writes(ins[k], ice.index, [3]):
            raise ValueError('альфу льда перезаписали раньше, чем на неё умножили')
    if alpha is None:
        raise ValueError('нет умножения на альфу льда')
    depth, depths = 0, []
    for w in ins:
        depth -= w[0] & 0x7ff in CLOSES
        depths.append(depth)
        depth += w[0] & 0x7ff in OPENS
    if depths[tiling] or depths[sample] or depths[alpha] \
            or any(w[0] & 0x7ff in EXITS for w in ins[tiling:alpha + 1]):
        raise ValueError('тайлинг, выборка или альфа льда внутри блока, или между ними выход из шейдера')
    edge = _edge_index(ins)
    ops = mkx_dxbc.operands(ins[alpha])
    dest, src = ins[alpha][ops[0].start:ops[0].end], ins[alpha][ops[2].start:ops[2].end]
    lanes = [c for c in range(4) if ops[0].select >> c & 1]
    new = [OP_MUL] + dest + src + _cb_operand(lanes, edge)
    new[0] |= len(new) << 24
    ins.insert(alpha + 1, new)
    saved = mkx_dxbc.compact_immediates(ins, len(new))
    if saved < len(new):
        raise ValueError(f'места под вставку {saved} слов из {len(new)}')
    ins[alpha + 2:alpha + 2] = [[1 << 24 | mkx_dxbc.OPCODE_NOP]] * (saved - len(new))
    return edge


@functools.lru_cache(maxsize=None)
def trait_wipe_guids():
    """GUID карт шейдеров восьми материалов BaseMaterials_TraitWipe у B: они же ключи их копий в других костюмах."""
    pkg = Package.load(os.path.join(BACKUP, 'CHAR_Raiden_B.xxx'))
    return frozenset(mkx_shadermap.set_guids(pkg, mkx_shadermap.shader_maps(pkg), TRAIT_WIPE))


def trait_wipe_pixel_shaders(pkg):
    """{смещение блока: (кеш, блок)} — пиксельные шейдеры материалов TraitWipe, которые есть у B."""
    found = mkx_shadermap.pixel_shaders(mkx_shadermap.shader_maps(pkg), trait_wipe_guids())
    return {off: (m.cache, blob) for off, (m, _, blob) in found.items()}


def redden_ice(pkg):
    """Лёд полосы TraitWipe (ICE) в цвет кромки: код шейдеров той же длины, MD5 и CRC пересчитаны.

    В шейдере полоса = (лёд + альбедо + френель) × альфа льда × маска; после правки она ещё × FX_EdgeColor.
    Место под вставку дают сокращённые непосредственные операнды (mkx_dxbc.compact_immediates), остаток — nop.
    Возвращает ([(кеш, смещение блока, индекс FX_EdgeColor в cb0)], [(кеш, смещение)] замороженных, не тронутых).
    """
    shaders = trait_wipe_pixel_shaders(pkg)
    if len(shaders) != ICE_SHADER_COUNT:
        raise ValueError(f'пиксельных шейдеров TraitWipe {len(shaders)}, ожидалось {ICE_SHADER_COUNT}')
    done, frozen = [], []
    for offset, (cache, blob) in sorted(shaders.items()):
        if mkx_hvs.is_frozen(pkg, blob.offset, blob.offset + blob.size + 4):
            frozen.append((cache, offset))
            continue
        ins = mkx_dxbc.instructions(mkx_dxbc.program(pkg.data, blob)[1])
        edge = _redden_ice_program(ins)
        mkx_dxbc.rewrite(pkg, blob, ins)
        done.append((cache, offset, edge))
    return done, frozen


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


def paint_hat_glow(pkg, skin):
    mic, param = HAT_GLOW
    old = mm.vector_params(pkg, mic)[param]
    peak = max(old[:3])
    mm.set_vector_param(pkg, mic, param, tuple(c * peak for c in lightning_rgb(skin)) + (old[3],))
    return f'{mic}.{param}: {tuple(round(x, 2) for x in old)} -> цвет молний той же силы'


def paint_script(pkg, skin):
    report = recolor_fx(pkg, skin, TEXTURES) + [paint_hat_glow(pkg, skin)]
    if skin.scene_lights:
        report.append(patch_scene_lights(pkg, skin))
    return report


def paint_trait(pkg, skin):
    return recolor_fx(pkg, skin, TRAIT_TEXTURES)


def paint_select(pkg, skin):
    """Экран выбора. Из текстур молний в пакете только TRAIT_TEXTURES; остальные текстуры эффектов — серые
    маски (*_Pmsk, RA_Lightning_Block_Pmsk тоже), их не трогаем. Иконки вариаций в кругах — JPEG в общем
    ui_ps_CharGrid, не здесь."""
    return recolor_fx(pkg, skin, TRAIT_TEXTURES) + [paint_hat_glow(pkg, skin)]


SELECT = 'UI_PS_RAIDEN_SCRIPTASSETS'
PAINTERS = {'CHAR_Raiden_B': paint_char, 'Char_Raiden_B_ScriptAssets': paint_script,
            'TRAIT_Raiden1_ScriptAssets': paint_trait, 'TRAIT_Raiden2_ScriptAssets': paint_trait,
            'TRAIT_Raiden3_ScriptAssets': paint_trait, SELECT: paint_select}


def painters(skin):
    """Пакеты пункта: копии наборов вспышек в других костюмах — только если скин их красит."""
    return dict(PAINTERS, **({name: paint_copy for name in COPIES} if touches_effects(skin) else {}))


def first_change(pkg):
    a, b = np.frombuffer(pkg._orig, np.uint8), np.frombuffer(bytes(pkg.data), np.uint8)
    diff = np.flatnonzero(a != b)
    return int(diff[0]) if len(diff) else None


def paint_package(src, dst, name, skin):
    """Пакет src (оригинал или пакет с экипировкой) -> dst того же размера. Замороженные байты не даст изменить
    Package.save, итог сверяет mkx_hvs.check в build."""
    pkg = Package.load(src)
    report = painters(skin)[name](pkg, skin)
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
    for name in painters(skin):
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
    # Костюм окно берёт из имени пакета CHAR_Raiden_<буква>.xxx; с копиями в A, C, I их четыре, поэтому явно.
    meta = {'format': 1, 'id': skin.id, 'title': skin.title, 'hero_id': 'Raiden', 'hero_title': 'Рейден',
            'costume': 'B', 'packages': packages}
    with open(os.path.join(out_dir, 'skin.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return meta, report


def variant(skin, edge=False, scene_lights=False, id_prefix=None, grey_ice=False, red_ice=False):
    """Скин с ключами командной строки: id и название пункта говорят, что в нём включено."""
    title, sid = skin.title, skin.id
    if id_prefix:
        sid = sid.replace('raiden-colors-test', id_prefix, 1)
        title = title.replace(' (тест)', f' (тест, {id_prefix})')
    edge = edge or red_ice
    if edge:
        sid, title = sid + '-edge', title.replace(' (тест', ', с кромкой (тест')
    if red_ice:
        sid, title = sid + '-redice', title.replace(' (тест', ', со льдом в цвет молний (тест')
    if grey_ice:
        sid, title = sid + '-greyice', title.replace(' (тест', ', с серым льдом (тест')
    if scene_lights:
        sid, title = sid + '-lights', title.replace(' (тест', ', со светом сцен (тест')
    return dataclasses.replace(skin, id=sid, title=title, edge=skin.edge or edge,
                               scene_lights=skin.scene_lights or scene_lights, grey_ice=skin.grey_ice or grey_ice,
                               red_ice=skin.red_ice or red_ice)


def main():
    ap = argparse.ArgumentParser(description='Скины турнирного Рейдена: «Багровый монах» и «Лиловая буря»')
    ap.add_argument('out', help='папка, в неё лягут <id>/ обоих скинов')
    ap.add_argument('--skin', choices=sorted(SKINS), action='append', help='только этот скин (можно повторить)')
    ap.add_argument('--edge', action='store_true', help='красить и FX_EdgeColor; id получает суффикс -edge')
    ap.add_argument('--grey-ice', action='store_true',
                    help='лёд в полосе по телу Вытеснителя заменить серой текстурой; id получает суффикс -greyice')
    ap.add_argument('--red-ice', action='store_true',
                    help='лёд в полосе по телу Вытеснителя в цвет кромки правкой кода шейдеров; включает --edge, '
                         'id получает суффиксы -edge-redice')
    ap.add_argument('--scene-lights', action='store_true',
                    help='красить свет сцен рентгена (порядок байт не проверен в игре); id получает суффикс -lights')
    ap.add_argument('--id-prefix', help='вместо raiden-colors-test в id пункта, например raiden-lightning-test')
    args = ap.parse_args()
    for key in args.skin or SKINS:
        skin = variant(SKINS[key], args.edge, args.scene_lights, args.id_prefix, args.grey_ice, args.red_ice)
        meta, report = build(skin, os.path.join(args.out, skin.id))
        print(f'{skin.id}: шляпа остаётся соломенной (на листе {skin.hat}), кромка вспышек '
              f'{"своя" if skin.edge else "голубая"}, лёд полосы {"серый" if skin.grey_ice else "в цвет молний" if skin.red_ice else "голубой"}, '
              f'свет сцен {"свой" if skin.scene_lights else "голубой"}')
        for name, lines in report.items():
            print(' ', name)
            for line in lines:
                print('   ', line)


if __name__ == '__main__':
    main()
