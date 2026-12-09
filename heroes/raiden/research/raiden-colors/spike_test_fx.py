"""Пробный скин raiden-colors-test-fx2 (одноразовый): все молнии турнирного Рейдена — ярко-зелёные.

Первая версия (только пакеты костюма) показала: общие эффекты игра берёт из Char_Raiden_B_ScriptAssets,
а синими остались эффекты, которые есть только в пакетах вариаций — искры у рук «Бога грома»
(RA_Trait1_ArmSparx_FX, RA_ChargedHands_Attack_Large_Loop*) и ловушка «Повелителя бурь» (RA_LightningTrap*).
Зелёный — потому что его нет ни в ванильных молниях, ни в крови.

Что перекрашено:
- Char_Raiden_B_ScriptAssets: цвета всех систем частиц (синие и голубые отсчёты), 7 цветных текстур молний,
  свечение шляпы третьей вариации (Raiden_A_Hat_Trait3_MIC.GLOW_Color);
- TRAIT_Raiden1/2/3_ScriptAssets: цвета всех систем частиц и 2 цветные текстуры молний;
- CHAR_Raiden_B: кромка вспышек тела FX_EdgeColor во всех материалах (значение по умолчанию лежит
  в хвосте скомпилированного материала, MITV его не задают), свечение глаз EmissiveColor.

Текстуры *_Pmsk не трогаем: это упакованные маски, каждый канал — свой узор (у RA_Lightning_Block_Pmsk
каналы не коррелируют), сдвиг оттенка переложил бы узор в чужой канал.

Запуск из корня репозитория (оригиналы пакетов — в tools/backup/):
    .venv/bin/python heroes/raiden/research/raiden-colors/spike_test_fx.py tools/out/raiden-colors-test-fx2
"""
import colorsys
import hashlib
import json
import os
import struct
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..', 'tools'))
sys.path.insert(0, TOOLS)
sys.path.insert(0, os.path.join(HERE, '..', '..', 'skins', 'concepts', 'raiden-tournament'))

import mkx_material as mm  # noqa: E402
import mkx_particles  # noqa: E402
import mkx_texture  # noqa: E402
import skinpatch  # noqa: E402
from mkx_package import Package  # noqa: E402

BACKUP = os.path.join(TOOLS, 'backup')
GREEN = (0.12, 1.0, 0.18)
EDGE_OLD = (0.75, 1.25, 1.5, 0.0)
EDGE_NEW = (0.35, 1.7, 0.4, 0.0)
EYES = {'RA_B_EyesMouth_MIC': 'EmissiveColor', 'RA_B_EyeFilm_MIC': 'EmissiveColor',
        'RA_B_Xray_GN_Eyeball_MIC': 'EmissiveColor'}
TEXTURES = ['FX_Electricity_ArcBolt_1_Diff', 'FX_Electricity_Growbolt_1_DiffA', 'FX_Electricity_Growbolt_2_DiffA',
            'FX_Electricity_Growbolt_3_DiffA', 'FX_Electricity_Growbolt_4_DiffA', 'FX_Electricity_TriBolt_DiffA',
            'FX_TYL_Electricity_2_Diff']
TRAIT_TEXTURES = ['FX_Electricity_TriBolt_DiffA', 'FX_TYL_Electricity_2_Diff']
TRAITS = ['TRAIT_Raiden1_ScriptAssets', 'TRAIT_Raiden2_ScriptAssets', 'TRAIT_Raiden3_ScriptAssets']
SKIN_ID = 'raiden-colors-test-fx2'


def green_hue(rgb):
    """Синие и голубые отсчёты (180–300°) — в зелёный той же яркости; серые и тёплые не трогаем."""
    return mkx_particles.retint(rgb, (180, 300), 0.1, GREEN, 0.2)


def recolor_texture(pkg, name):
    tex = mkx_texture.read_texture(pkg, name)
    img = mkx_texture.decode_mip(pkg, tex.mips[0])
    alpha = img.getchannel('A')
    hsv = np.asarray(img.convert('RGB').convert('HSV')).copy()
    h, s = hsv[..., 0].astype(int), hsv[..., 1]
    blue = (h >= 128) & (h <= 213) & (s > 20)  # 180–300° в шкале 0–255
    hsv[..., 0] = np.where(blue, 85, h)        # 120°
    out = Image.fromarray(hsv, 'HSV').convert('RGB')
    out.putalpha(alpha)
    mkx_texture.replace_texture(pkg, name, out)
    return int(blue.mean() * 100)


def patch_edge_color(pkg):
    """FX_EdgeColor: значение по умолчанию в хвостах материалов и в выражениях-параметрах."""
    names = {n: i for i, n in enumerate(pkg.names)}
    kind = struct.pack('<ii', names['FMaterialUniformExpressionVectorParameter'], 0)
    param = struct.pack('<ii', names['FX_EdgeColor'], 0)
    old = struct.pack('<4f', *EDGE_OLD)
    in_tails = 0
    for e in pkg.exports:
        if e.class_name != 'Material':
            continue
        _, start = mm._tag_list(pkg, e.offset)
        end = e.offset + e.size
        at = bytes(pkg.data[start:end]).find(kind + param)
        while at >= 0:
            pos = start + at + 16
            if bytes(pkg.data[pos:pos + 16]) != old:
                raise ValueError(f'{e.name}: FX_EdgeColor по умолчанию не {EDGE_OLD}')
            struct.pack_into('<4f', pkg.data, pos, *EDGE_NEW)
            in_tails += 1
            at = bytes(pkg.data[start:end]).find(kind + param, at + 1)
    in_exprs = 0
    for e in pkg.exports:
        if e.class_name != 'MaterialExpressionVectorParameter':
            continue
        spans = {s.name: s for s in mm._tag_list(pkg, e.offset)[0]}
        if 'ParameterName' in spans and mm._name(pkg, spans['ParameterName'].value) == 'FX_EdgeColor' \
                and 'DefaultValue' in spans:
            struct.pack_into('<4f', pkg.data, spans['DefaultValue'].value, *EDGE_NEW)
            in_exprs += 1
    return in_tails, in_exprs


def recolor_fx(pkg, textures):
    systems = sorted({e.name for e in pkg.exports if e.class_name == 'ParticleSystem'})
    colors = sum(mkx_particles.recolor_system(pkg, s, green_hue) for s in systems)
    print(f'  частицы: {len(systems)} систем, {colors} цветов')
    for t in textures:
        print(f'  текстура {t}: синего {recolor_texture(pkg, t)}%')


def build_trait(pkg):
    recolor_fx(pkg, TRAIT_TEXTURES)


def build_script_assets(pkg):
    recolor_fx(pkg, TEXTURES)
    mm.set_vector_param(pkg, 'Raiden_A_Hat_Trait3_MIC', 'GLOW_Color', (0.2, 1.0, 0.3, 1.0))
    print('  Raiden_A_Hat_Trait3_MIC.GLOW_Color')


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


def build_char(pkg):
    tails, exprs = patch_edge_color(pkg)
    print(f'  FX_EdgeColor: хвостов {tails}, выражений {exprs}')
    for exp in pkg.exports:
        param = EYES.get(exp.name)
        slot = vector_slots(pkg, exp).get(param) if param else None
        if slot is None:
            continue
        old = mm.COLOR.unpack_from(pkg.data, slot)
        peak = max(old[:3]) or 1.0
        mm.COLOR.pack_into(pkg.data, slot, 0.1 * peak, peak, 0.15 * peak, old[3])
        print(f'  {exp.name}.{param}: {tuple(round(x, 2) for x in old)} -> зелёный той же силы')


def preview(path):
    """Кадр из игры с зелёными молниями и глазами — картинка пункта в F7."""
    import paint_concepts as pc
    raw = np.asarray(Image.open(pc.SRC).convert('RGB').crop(pc.CROP)).astype(np.float32)
    z = pc.zones(raw)
    hue, s, v = pc.hsv(raw / 255.0)
    t = np.array(GREEN, np.float32) / max(GREEN)
    out = raw / 255.0
    for key in ('light', 'eyes'):
        se = (np.clip(s * 1.7, 0, 1) ** 0.6)[..., None]
        vb = np.where(z[key] > 0.6, np.maximum(v, 0.55), v)
        col = vb[..., None] * ((1 - se) + se * t)
        m = z[key][..., None]
        out = out * (1 - m) + col * m
    img = Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8))
    img.thumbnail((1024, 1024), Image.LANCZOS)
    img.save(path, 'JPEG', quality=90)


def main(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    packages = {}
    builds = [('Char_Raiden_B_ScriptAssets', build_script_assets), ('CHAR_Raiden_B', build_char)]
    for name, build in builds + [(t, build_trait) for t in TRAITS]:
        src = os.path.join(BACKUP, name + '.xxx')
        print(name)
        pkg = Package.load(src)
        build(pkg)
        tmp = os.path.join(out_dir, name + '.xxx')
        pkg.save(tmp, target_size=os.path.getsize(src))
        orig, res = open(src, 'rb').read(), open(tmp, 'rb').read()
        os.remove(tmp)
        if len(res) != len(orig):
            raise ValueError(f'{name}: {len(res)} байт вместо {len(orig)}')
        patch = skinpatch.make_patch(orig, res)
        if skinpatch.apply_patch(orig, patch) != res:
            raise ValueError(f'{name}: патч не воспроизводит пакет')
        with open(os.path.join(out_dir, name + '.patch'), 'wb') as f:
            f.write(patch)
        packages[name + '.xxx'] = {'size': len(orig), 'original_sha256': hashlib.sha256(orig).hexdigest(),
                                   'result_sha256': hashlib.sha256(res).hexdigest(), 'patch': name + '.patch'}
        print(f'  размер {len(res)} = оригинал, патч {len(patch) / 2**20:.1f} МБ')
    preview(os.path.join(out_dir, 'preview.jpg'))
    meta = {'format': 1, 'id': SKIN_ID,
            'title': f'{SKIN_ID} — тест 2: зелёные молнии турнирного костюма и вариаций',
            'hero_id': 'Raiden', 'hero_title': 'Рейден', 'packages': packages}
    with open(os.path.join(out_dir, 'skin.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print('готово:', out_dir)


if __name__ == '__main__':
    main(sys.argv[1])
