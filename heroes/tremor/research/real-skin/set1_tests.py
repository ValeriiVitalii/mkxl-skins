"""Тестовые пункты меню для вещей «Набора 1», которые пользователь ещё не одобрил.

Каждая вещь — функция build(out, base) в build_set1_<ключ>.py или set1_<ключ>.py: пакет -> пакет того же размера. Тестовый пункт — это
«Набор 1 — По умолчанию» с «Друзой» и поясом плюс одна вещь (или несколько), в меню он называется «Набор 1 — тест: …».
Папки для меню лежат в build/set1-tests/menu/, отдельно от build/druza-skins/menu/: та целиком уходит
в установщик и архив. В папку игры отсюда ничего не пишется.

Запуск: ../../../../.venv/bin/python set1_tests.py [ключи]      — без ключей собирает все пункты
"""
import importlib
import os
import shutil
import sys

from donor import ROOT       # первым: добавляет корень проекта в путь импорта
import druza_skins

HERE = os.path.dirname(os.path.abspath(__file__))
# «Набор 1 — По умолчанию» без новых вещей: «Друза» и пояс
BASE = os.path.join(druza_skins.BUILD, druza_skins.PLAIN_ID, 'belt', druza_skins.CHAR)
TESTS = os.path.join(HERE, 'build', 'set1-tests')
# ключ пункта -> (название, ключи вещей по порядку). В «stone» предплечья последние: они красят каменный
# прямоугольник предплечья, из которого остальные вещи берут камень. Свечение в «stone» не входит: оно меняет
# материал металла и в игре может не загрузиться, а каменные вещи сделаны уже проверенными в игре приёмами.
# Свечения вариантом 1 (set1_glow.build) среди пунктов нет: оно правит таблицу импортов, с таким пакетом
# игра не запускается, и druza_skins.pack его не упакует
ITEMS = {
    'mask': ('каменная маска', ('mask',)),
    'back': ('плиты на спине', ('back',)),
    'arms': ('предплечья и кулаки', ('arms',)),
    'stone': ('всё каменное вместе', ('mask', 'back', 'arms')),
    'glow-b': ('свечение кристаллов, вариант 2', ('glow-b',)),
}
# вещи, у которых сборка названа не build
BUILDS = {'glow-b': ('set1_glow', 'build_b')}


def item_id(key):
    return f'{druza_skins.PLAIN_ID}-test-{key}'


def layer_build(key):
    if key in BUILDS:
        module, name = BUILDS[key]
        return getattr(importlib.import_module(module), name)
    return druza_skins.layer_build(key)


def build_item(key, title, layers, root=TESTS, base=BASE):
    """layers — пары (имя, build). Промежуточные пакеты остаются в <root>/<key>/<n>-<имя>/, итог — в <root>/<key>/."""
    path = base
    for n, (name, build) in enumerate(layers, 1):
        path = build(os.path.join(root, key, f'{n}-{name}', druza_skins.CHAR), path)
    char = os.path.join(root, key, druza_skins.CHAR)
    shutil.copyfile(path, char)
    menu = os.path.join(root, 'menu', item_id(key))
    druza_skins.pack(menu, item_id(key), f'{druza_skins.SET_TITLE} — тест: {title}', char,
                     palette=f'test-{key}', palette_title=f'Тест: {title}')
    return menu


def main(keys):
    for key in keys or ITEMS:
        title, layers = ITEMS[key]
        layers = [(k, layer_build(k)) for k in layers]
        print(f'{title}: {build_item(key, title, layers)}')


if __name__ == '__main__':
    main(sys.argv[1:])
