"""«Порча Шиннока: аметист»: ядовито-зелёные кристаллы с фиолетовыми светящимися разломами, тёмная сталь.

Пишет skins/shinnok-amethyst/: текстуры цвета, рельефа и блеска, skin.json для inject.py и превью.
Текстуры строятся по тем же маскам и тонам, что у «Кровавого кристалла» (paint_blood_crystal.py), но без
крови, порезов и царапин. Оттенки костюма берутся из концептов (skins/concepts/shinnok-corruption), там же
нарисованы превью: вариант «2. Аметист и яд». Option — светлая лиловая ткань «Б5. Лунный туман» и броня «Кость»
(skins/concepts/shinnok-corruption/option_light.py).

Как TR_A1_Skin_T1_Crystal_MIC красит кожу (проверено в игре цветами-метками): GlowColor светит по всему
кристаллу (Pmsk.A), GlowColor_Alt — по трещинам, а трещины — белое в Pmsk.B (осколки там 0, камень 0.5).
BaseColor — светящаяся кайма по краям силуэта, а не цвет тела. Pmsk.G на свечение на глаз не влияет.
"""
import importlib.util
import json
import os

import numpy as np
from PIL import Image

import paint_blood_crystal as bc

HERE = os.path.dirname(os.path.abspath(__file__))
DST = os.path.join(HERE, 'skins', 'shinnok-amethyst')
CONCEPTS = os.path.join(HERE, 'skins', 'concepts', 'shinnok-corruption', 'paint_concepts.py')
MAIN_KEY, BODY_KEY = 'main_2_amethyst', 'amethyst'
# Ткань в текстуре почти чёрная, и оттенок её осветляет слабо: в игре W (3.1, 2.85, 3.6) вышла едва светлее
# основной (0.75, 0.55, 1.0). Поэтому светлой ткани нужны числа около 30.
OPTION = {'cloth': (31.5, 28.9, 36.4), 'leather': (0.5, 0.46, 0.42), 'trim': (2.4, 2.2, 1.7)}
# Доля оттенка ткани в превью, подобрана по тому же скрину (в концептах по умолчанию 0.7 — ткань выходила светлее,
# чем в игре).
CLOTH_SHARE = 0.3
SEED = 666

# Тело кристалла светится зелёным GlowColor, по краям пурпурная кайма BaseColor, трещины — яркий аметист
# GlowColor_Alt (тусклый зелёный на зелёном теле читался тёмными линиями).
CRYSTAL = {
    'BaseColor': [0.24, 0.02, 0.6, 1.0],
    'ALTERNATE_AlbedoTint': [0.8, 0.07, 2.0, 1.0],
    'GlowColor': [0.5, 2.6, 0.08, 1.0],
    'GlowColor_Alt': [2.6, 0.4, 5.4, 1.0],
    'BaseColor_Alt': [3.0, 0.25, 7.5, 1.0],
}
# Оболочка приёма Crystallization. Её шейдер умножает глубокие грани на (0.2, 0.2, 1): у красного скина
# это давало фиолетовый, тут он как раз нужен.
MIMIC = {'MainTint': [0.4, 0.04, 0.9, 1.0], 'Refraction_Tint': [0.55, 0.2, 0.9, 0.0],
         'Environment_Tint': [0.6, 0.35, 0.9, 0.0]}
# Кристаллы в приёмах: тёмный аметист с зелёным свечением.
CRYSTAL_BODY = [0.06, 0.005, 0.15, 1.0]
CRYSTAL_GLOW = [1.0, 5.0, 0.2, 1.0]
PROJECTILE = {'BaseColor': CRYSTAL_BODY, 'GlowColor': CRYSTAL_GLOW, 'GlowColor_Alt': [0.1, 0.5, 0.1, 1.0]}
ROCKFIST = {'BaseColor': [0.26, 0.02, 0.65, 1.0], 'GlowColor': [0.32, 1.6, 0.05, 1.0],
            'GlowColor_Alt': [0.4, 2.0, 0.12, 1.0]}
INTERACT = {'BaseColor': [0.28, 0.02, 0.7, 1.0], 'GlowColor': [0.6, 3.0, 0.1, 1.0]}
SUMMON = {'BaseColor': [0.18, 0.16, 0.22, 1.0], 'GlowColor': [0.9, 4.5, 0.15, 1.0],
          'GlowColor_Alt': [0.03, 0.16, 0.03, 1.0]}
# retint сохраняет пиковую яркость, а пик у пурпура в синем, который тёмный на глаз: осколки светлее чистого
# пурпура, иначе пропадают на тёмном фоне.
PARTICLES = [{'match': 'Crystal', 'hue_range': [70, 230], 'min_sat': 0.2, 'tint': [0.7, 0.12, 1.0], 'floor': 0.15}]
# Шипы шара и пилы: обсидиан — почти чёрное стекло с бело-лиловыми переливами по краям (вариант H из
# skins/concepts/shinnok-corruption/mock_spikes_dark.jpg). Переливы дают BaseColor-кайма, тело тёмное от
# GlowColor. Своих параметров у материала шипов помещается только два, трещины шипов светятся GlowColor_Alt шара.
SPIKE_COLORS = {'Tremor_Buzzsaw_Crystal_MIC': {'template': 'Tremor_Projectile_Crystal_MIC', 'colors': {
    'GlowColor': [0.06, 0.03, 0.12, 1.0], 'BaseColor': [1.0, 0.8, 1.5, 1.0]}}}
# Ground Pulse: зеленоватый отсвет порчи при той же яркости, что у красного (яркость множителя около 0.98).
QUAKE = {'match': '^TR_Ground(Pound|Quake)_', 'multiply': [0.6, 1.15, 0.45]}

# Тона текстуры, sRGB-множители яркости оригинала, как в paint_blood_crystal.paint.
COSTUME_TONE = [0.44, 0.38, 0.36]
METAL_TONE = [0.56, 0.57, 0.61]
ROCK_TONE = [0.50, 0.49, 0.53]
# Каменная кожа концепта — серо-лиловая: серый «Кровавого кристалла» (0.72, 0.70, 0.70) на (0.72, 0.675, 0.79).
STONE_TONE = [0.51, 0.475, 0.56]
# Заклёпки-камни (в оригинале янтарные, у красного скина кровавые): ядовито-зелёные.
GEM = [0.22, 0.6, 0.08]
# Трещины, мелкая сетка и щели между осколками в цвете — тот же аметист, что светится в них.
CRACK = [0.62, 0.22, 0.9]
# Превью: в игре кристалл зелёный от свечения, а не тёмный аметист тела из концепта.
PREVIEW_CRYSTAL = [(5, 14, 6), (40, 140, 35), (170, 240, 140)]
PREVIEW_GLOW = (190, 90, 255)


def load_concepts():
    spec = importlib.util.spec_from_file_location('paint_concepts', CONCEPTS)
    pc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pc)
    return pc


def tints(pc):
    main = next(v for v in pc.MAIN if v['key'] == MAIN_KEY)
    rgba = lambda t: [float(c) for c in t] + [1.0]
    return ({k: rgba(v) for k, v in main['tints'].items()}, {k: rgba(v) for k, v in OPTION.items()})


def skin_spec(main, option):
    cloth, leather, metal = main['cloth'], main['leather'], main['trim']
    o_cloth, o_leather, o_metal = option['cloth'], option['leather'], option['trim']
    return {
        'CHAR_Tremor_A': {
            'textures': {'Tremor_A1_Diff': 'Tremor_A1_Diff.png', 'Tremor_A1_Pmsk': 'Tremor_A1_Pmsk.png',
                         'Tremor_A1_Norm': 'Tremor_A1_Norm.png'},
            'materials': {
                'TR_A1_Skin_T1_Crystal_MIC': CRYSTAL,
                'Tremor_CrystalMimic_MIC': MIMIC,
                'TR_A1_Cloth1_AP_MIC': {'PRIMARY_AlbedoTint': o_cloth, 'ALTERNATE_AlbedoTint': o_cloth},
                'TR_A1_Leather1_AP_MIC': {'PRIMARY_AlbedoTint': o_leather, 'ALTERNATE_AlbedoTint': o_metal},
                'TR_A1_Leather2_AP_MIC': {'ALTERNATE_AlbedoTint': o_metal},
                'TR_A1_Metal_AP_MIC': {'PRIMARY_AlbedoTint': o_metal},
            },
            'scalars': {'TR_A1_Metal_MIC': {'PRIMARY_Specularity': 1.0, 'PRIMARY_Metallic': 0.95}},
            # Те же места под цвета, что у «Кровавого кристалла»: почему выброшены именно эти скаляры —
            # в paint_blood_crystal.py.
            'add_colors': {
                'TR_A1_Leather2_AP_MIC': {
                    'template': 'TR_A1_Leather1_AP_MIC', 'colors': {'PRIMARY_AlbedoTint': o_leather},
                    'drop_scalars': ['PRIMARY_DetailNormal_Tiling', 'ALTERNATE_DetailNormal_Blend']},
                'TR_A1_Cloth1_MIC': {
                    'template': 'TR_A1_Cloth1_AP_MIC',
                    'colors': {'PRIMARY_AlbedoTint': cloth, 'ALTERNATE_AlbedoTint': cloth},
                    'drop_scalars': ['PRIMARY_DetailNormal_Blend', 'PRIMARY_Metallic', 'ALTERNATE_DetailAO_Blend']},
                'TR_A1_Leather1_MIC': {
                    'template': 'TR_A1_Leather1_AP_MIC',
                    'colors': {'PRIMARY_AlbedoTint': leather, 'ALTERNATE_AlbedoTint': metal},
                    'drop_scalars': ['PRIMARY_DetailNormal_Blend', 'PRIMARY_Metallic']},
                'TR_A1_Leather2_MIC': {
                    'template': 'TR_A1_Leather1_AP_MIC',
                    'colors': {'PRIMARY_AlbedoTint': leather, 'ALTERNATE_AlbedoTint': metal},
                    'drop_scalars': ['PRIMARY_DetailNormal_Tiling', 'PRIMARY_Metallic', 'ALTERNATE_DetailNormal_Blend']},
                'TR_A1_Metal_MIC': {
                    'template': 'TR_A1_Metal_AP_MIC', 'colors': {'PRIMARY_AlbedoTint': metal},
                    'drop_scalars': ['PRIMARY_DetailNormal_Blend', 'PRIMARY_Roughness']},
            },
        },
        'Char_Tremor_A_ScriptAssets': {
            'materials': {'Tremor_CrystalRock_MIC': PROJECTILE, 'Tremor_Projectile_Crystal_MIC': PROJECTILE,
                          'Tremor_RockFist_Crystal_MIC': ROCKFIST, 'Tremor_InteractRock_MIC': INTERACT},
            'particles': PARTICLES + [QUAKE],
            'references': bc.SPIKE_REFS,
            'own_colors': SPIKE_COLORS,
        },
        'TRAIT_TREMOR1_SCRIPTASSETS': {'particles': [QUAKE]},
        'UI_PS_TREMOR_SCRIPTASSETS': {'materials': {'Tremor_RockFist_Crystal_MIC': ROCKFIST}},
        'TRAIT_TREMOR3_SCRIPTASSETS': {
            'materials': {'Tremor_Projectile_Crystal_MIC': PROJECTILE, 'Tremor_InteractRock_MIC': INTERACT,
                          'Tremor_RockSumShort_MIC': SUMMON},
            'particles': PARTICLES,
            'references': bc.SPIKE_REFS,
            'own_colors': SPIKE_COLORS,
        },
    }


def paint(diff, pmsk, norm):
    rng = np.random.default_rng(SEED)
    m = bc.regions(diff, pmsk)
    lum = m['lum']
    crack = np.array(CRACK, np.float32)
    # Сетка мелких трещин по кристаллу, как у красного скина: рельеф, аметистовая линия в цвете и трещина в Pmsk.B.
    frac = bc.fractures(rng) * bc.up(m['rock']) * (1 - bc.up(m['cracks']))
    new_norm = bc.relief_normals(norm, -0.8 * bc.blur(frac, 0.7), strength=1.1)

    shade = np.power(lum, 1.05)[..., None]
    out = shade * np.array(COSTUME_TONE, np.float32)
    for key, tone in (('skin', STONE_TONE), ('metal', METAL_TONE), ('rock', ROCK_TONE)):
        w = m[key][..., None]
        out = out * (1 - w) + shade * np.array(tone, np.float32) * w
    gold = m['gold'][..., None]
    out = out * (1 - gold) + np.array(GEM, np.float32) * (0.4 + lum[..., None]) * gold
    crack_w = (m['cracks'] * m['rock'])[..., None]
    out = out * (1 - crack_w) + crack * (0.6 + 0.6 * lum[..., None]) * crack_w
    out *= (0.82 + 0.3 * bc.fractal_noise(bc.LO, 6, rng, base=6))[..., None]
    f = bc.down(frac)[..., None]
    out = out * (1 - 0.7 * f) + crack * (0.5 + 0.6 * lum[..., None]) * 0.7 * f
    # Где осколки кристалла рассыпаны по каменной коже, щели между ними — камень (Pmsk.A = 0) и в игре тёмные.
    # Они становятся трещинами: это места, где Pmsk.G светлый вне кристалла, плюс кайма вокруг каждого осколка.
    gap = pmsk[..., 1] / 255.0 * (1 - pmsk[..., 3] / 255.0)
    # Pmsk.A частично светлый и на штанах, ремнях и поясе, где каналы значат другое. Острова каменной кожи с
    # кристаллом (грудь, предплечья, кисти) — единственные места, где Pmsk.G не пуст: правки B только рядом с ними.
    zone = (bc.blur((pmsk[..., 1] > 12).astype(np.float32), 60.0) > 0.02).astype(np.float32)
    # Камень в Pmsk.B серый (0.5): кайма только по нему, чтобы не задеть костюм. Поля вокруг островов развёртки
    # тёмные и тоже серые в B: без порога по яркости кайма легла бы светящимся швом по краю кисти.
    stone = bc.smoothstep(0.12, 0.05, np.abs(pmsk[..., 2] / 255.0 - 0.5)) * bc.smoothstep(0.15, 0.25, lum)
    ring = bc.smoothstep(0.04, 0.3, bc.blur(m['rock'], 3.0)) * (1 - m['rock']) * stone
    gap = np.maximum(gap, ring * zone)
    out = out * (1 - gap[..., None]) + crack * (0.5 + 0.6 * lum[..., None]) * gap[..., None]
    rgb = diff[..., :3] / 255.0
    face = (bc.face_mask() * (1 - m['rock']) * bc.smoothstep(0.24, 0.34, bc.blur(lum.astype(np.float32), 8)))[..., None]
    face_col = (0.75 * lum[..., None] * np.array([1.0, 0.95, 0.93], np.float32) + 0.25 * rgb) * 0.9
    out = out * (1 - face) + face_col * face
    new_diff = np.dstack([np.clip(out, 0, 1) * 255.0, diff[..., 3]]).astype(np.uint8)

    # Сетка в Diff тоньше пикселя: трещина в масках шире самой линии, иначе в игре она тёмная. Pmsk.G на вид не
    # влияет, но правки в нём оставлены такими, какими их проверяли в игре (тест 8).
    wide = np.clip(bc.blur(bc.down(frac), 0.8) * 2.2, 0, 1)
    glow = pmsk[..., 1] / 255.0
    glow = np.maximum(glow, 0.5 * bc.blur(glow, 2.0) * m['rock'])
    glow = np.clip(glow + 0.85 * wide, 0, 1)
    kind = pmsk[..., 2] / 255.0
    kind = kind * (1 - gap) + gap
    kind = np.maximum(kind, wide * m['rock'] * zone)
    new_pmsk = np.round(np.dstack([pmsk[..., 0], glow * 255.0, kind * 255.0, pmsk[..., 3]])).astype(np.uint8)
    return new_diff, new_pmsk, new_norm


def previews(pc, main, option):
    """Превью для переключателя — кадры концепта: основная окраска и Option, кристалл как в игре."""
    raw = np.asarray(Image.open(pc.SRC).convert('RGB').crop(pc.CROP)).astype(np.float32)
    z = pc.zones(raw)
    body = pc.BODIES[BODY_KEY]
    seen = dict(body, crystal=PREVIEW_CRYSTAL, glow=PREVIEW_GLOW)
    painted = pc.paint_body(pc.clean_frame(raw, z), z, seen)
    pc.SHARE['cloth'] = CLOTH_SHARE
    for name, t in (('preview_main.jpg', main), ('preview_option.jpg', option)):
        out = pc.paint_gems(pc.paint_costume(painted, z, {k: v[:3] for k, v in t.items()}), z, body)
        Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(os.path.join(DST, name), quality=92)


def main():
    os.makedirs(DST, exist_ok=True)
    pc = load_concepts()
    main_tints, option_tints = tints(pc)
    diff, pmsk, norm = bc.load('Tremor_A1_Diff'), bc.load('Tremor_A1_Pmsk'), bc.load('Tremor_A1_Norm')
    new_diff, new_pmsk, new_norm = paint(diff, pmsk, norm)
    Image.fromarray(new_diff).save(os.path.join(DST, 'Tremor_A1_Diff.png'))
    Image.fromarray(new_pmsk).save(os.path.join(DST, 'Tremor_A1_Pmsk.png'))
    Image.fromarray(new_norm).save(os.path.join(DST, 'Tremor_A1_Norm.png'))
    Image.fromarray(new_diff).convert('RGB').resize((1024, 1024), Image.LANCZOS).save(
        os.path.join(DST, 'preview_diff.jpg'), quality=88)
    previews(pc, main_tints, option_tints)
    with open(os.path.join(DST, 'skin.json'), 'w') as f:
        json.dump(skin_spec(main_tints, option_tints), f, indent=2)
    print('saved to', DST)


if __name__ == '__main__':
    main()
