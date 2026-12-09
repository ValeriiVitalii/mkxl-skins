"""Тестовые пункты меню: «Набор 1 — Порча Шиннока, аметист» плюс свои цвета лавовой кожи («Металлический» стиль).

В «Металлическом» тело рисует материал TR_A1_Skin_T1_Molten_MIC, в других стилях он не используется, поэтому его
числа меняют только этот стиль. GLOW_Color — светящаяся сетка (в оригинале оранжевая), ALTERNATE_AlbedoTint —
оттенок слоя, который в Pmsk.A отмечен как запасной: осколки на груди и предплечьях и лиловые щели вокруг них.

Пакеты пишутся в build/menu/<id>/ рядом со скриптом, папку игры скрипт не трогает.
Запуск из корня репозитория: .venv/bin/python heroes/tremor/skins/concepts/metallic-lava/metal_tests.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
HERO = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path[:0] = [os.path.join(HERO, '..', '..', 'tools'), os.path.join(HERO, 'research', 'real-skin')]

import druza_skins  # noqa: E402
import mkx_material  # noqa: E402
from mkx_package import Package  # noqa: E402

MENU = os.path.join(druza_skins.BUILD, 'menu')
BASE_ID = 'tremor-shinnok-amethyst-set1'
MOLTEN = 'TR_A1_Skin_T1_Molten_MIC'
OUT = os.path.join(HERE, 'build')

# Оттенок сетки — индиго из макета C (262°). Сила подобрана так, чтобы на глаз была как у оранжевой 1.3, 0.25, 0:
# синий глаз видит тусклее, поэтому пик выше.
INDIGO = (0.75, 0.17, 1.75, 1.0)
# Зелёный из макета A (101°). Аметист в Diff почти без зелёного канала (линейно 0.04 против 0.03 у серых
# осколков), поэтому такой оттенок, скорее всего, позеленит и осколки, а не только щели. Это и проверяем.
GREEN = (0.15, 5.0, 0.06, 1.0)

TESTS = {
    'metal1': ('Металлический: индиго и зелёные щели', {'GLOW_Color': INDIGO, 'ALTERNATE_AlbedoTint': GREEN}),
    'metal2': ('Металлический: индиго, щели как есть', {'GLOW_Color': INDIGO}),
}


def item_id(key):
    return f'{BASE_ID}-test-{key}'


def build(key, title, params, out=OUT):
    with open(os.path.join(MENU, BASE_ID, 'skin.json'), encoding='utf-8') as f:
        base = json.load(f)
    char = os.path.join(out, key, druza_skins.CHAR)
    os.makedirs(os.path.dirname(char), exist_ok=True)
    with open(char, 'wb') as f:
        f.write(druza_skins.skin_file(MENU, base, druza_skins.CHAR))
    pkg = Package.load(char)
    for param, rgba in params.items():
        mkx_material.set_vector_param(pkg, MOLTEN, param, rgba)
    pkg.save(char, target_size=os.path.getsize(char))
    menu = os.path.join(out, 'menu', item_id(key))
    druza_skins.pack(menu, item_id(key), f'{druza_skins.SET_TITLE} — тест: {title}', char, base=base,
                     skins_dir=MENU, palette=f'test-{key}', palette_title=f'Тест: {title}')
    return menu


def main(keys):
    for key in keys or TESTS:
        title, params = TESTS[key]
        print(f'{title}: {build(key, title, params)}')


if __name__ == '__main__':
    main(sys.argv[1:])
