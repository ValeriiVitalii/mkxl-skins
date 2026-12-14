"""Комплект турнирного Рейдена для переключателя: предметы «Стража грозы» по одному и расцветки костюма.

Что такое комплект — tools/skin_kit.py. Здесь — чем Рейден отличается: сначала собирается геометрия предметов
(research/raiden-gear), потом ложится расцветка (paint_raiden_tournament), и в ней пропадает то, что красит снятый
предмет. Полный набор выходит байт в байт таким же, как у прежних пунктов set1_skins.py, проверенных в игре.

Запуск из корня репозитория: .venv/bin/python heroes/raiden/raiden_kit.py  ->  heroes/raiden/build/kit/menu/raiden-b/.
Нужно около 10 ГБ места на время сборки. Папку игры скрипт не трогает: комплект ставит tools/install_switcher.sh.
"""
import contextlib
import dataclasses
import io
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import paint_raiden_tournament as r  # noqa: E402  (добавляет tools/ в путь импорта)
import set1_skins as s1  # noqa: E402
import gear_lib  # noqa: E402
import gear_tests  # noqa: E402
import raiden_art  # noqa: E402
import skin_kit  # noqa: E402
from skin_kit import Item, Palette, Set  # noqa: E402

BUILD = os.path.join(HERE, 'build', 'kit')
KIT_ID = 'raiden-b'
META = {'id': KIT_ID, 'title': 'Рейден, турнирный', 'hero_id': s1.HERO_ID, 'hero_title': s1.HERO_TITLE,
        'costume': s1.COSTUME, 'costume_title': s1.COSTUME_TITLE}
# Порядок — порядок слоёв сборки (gear_tests.SET) и порядок карточек в окне.
ITEMS = (Item('pads', 'Наплечники', 'Пластины с кантом на обоих плечах'),
         Item('bracers', 'Наручи', 'С бляхой и вышитой молнией'),
         Item('shins', 'Поножи', 'Пластины на шнурах'),
         Item('belt', 'Пояс-жгут', 'С бумажными молниями'),
         Item('ofuda', 'Талисманы', 'Три опалённые полоски под шляпой'),
         Item('scorch', 'Опалённая шляпа', 'Следы молнии на соломе'))
SETS = (Set(s1.SET_ID, 'Страж грозы', ITEMS),)
PALETTES = (Palette(skin_kit.DEFAULT, 'Стандартная', ('#e6e8ea', '#2c3f66', '#8a7a3c')),
            Palette('crimson', 'Багровый монах', ('#a5161b', '#7d681c', '#2c2226')),
            Palette('violet', 'Лиловая буря', ('#34303c', '#4a35a8', '#8f7bf0')))
CHAR = s1.CHAR + '.xxx'
# Пакеты с талисманами на копиях шляпы: приём Повелителя бурь и экран выбора бойца.
HATS = (s1.SCRIPT, r.SELECT)


def skin_for(palette, items):
    """Расцветка под надетые предметы: краска снятого предмета из неё убирается, красить ей нечего."""
    skin = next(i.skin for i in s1.items() if i.palette == f'raiden-{palette}')
    if 'pads' not in items:
        skin = dataclasses.replace(skin, pads_paint=None, option_pads=None)
    if 'belt' not in items:
        skin = dataclasses.replace(skin, option_belt=None)
    return skin


def quiet(fn, *args, **kw):
    """Сборщики предметов печатают отчёты на десятки строк, а сочетаний сотни."""
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kw)


def step(item, dst, src, _base):
    quiet(gear_tests.MODULES[item].build, dst, src)
    errs = gear_lib.structure_errors(dst)
    if errs:
        raise ValueError(f'{dst}: меш испорчен: ' + '; '.join(errs))


def paint_costume(src, dst, palette, items):
    """Пакет костюма с предметами items (src) в расцветке palette. Возвращает путь к готовому пакету."""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if palette != skin_kit.DEFAULT:
        r.paint_package(src, dst, s1.CHAR, skin_for(palette, items))
        return dst
    trimmed = [i for i in items if i in s1.TRIMMED]
    if not trimmed:
        return src
    s1.red_option_pads(src, dst, trimmed)
    return dst


def paint_rest(root, hats, palette, worn):
    """Остальные пакеты сборки: {файл: путь}. Из предметов на них влияют только талисманы (worn): hats — пакеты HATS
    с ними."""
    base = {name: path for name, path in hats.items()} if worn else {}
    if palette == skin_kit.DEFAULT:
        return {name + '.xxx': path for name, path in base.items()}
    out = {}
    skin = skin_for(palette, ())
    for name in r.painters(skin):
        if name == s1.CHAR:
            continue
        dst = os.path.join(root, palette + ('-ofuda' if worn else ''), name + '.xxx')
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        r.paint_package(base.get(name, os.path.join(r.BACKUP, name + '.xxx')), dst, name, skin)
        out[name + '.xxx'] = dst
    return out


def build(out=BUILD, keep=False):
    """Папка комплекта <out>/menu/raiden-b. keep оставляет промежуточные пакеты в <out>/work."""
    work = os.path.join(out, 'work')
    if os.path.isdir(work):
        shutil.rmtree(work)
    kit = skin_kit.Kit(os.path.join(out, 'menu', KIT_ID), META, SETS, PALETTES, r.BACKUP)
    with skin_kit.workers() as pool:
        hats = {s1.SCRIPT: quiet(gear_tests.script_package, 'all', root=work),
                r.SELECT: quiet(gear_tests.ui_package, 'all', root=work)}
        gear = skin_kit.build_tree(os.path.join(work, 'gear'), CHAR, ITEMS, {'': gear_lib.ORIG}, step, pool)
        rest = {(p.id, worn): pool.submit(paint_rest, os.path.join(work, 'rest'), hats, p.id, worn)
                for p in PALETTES for worn in (False, True)}
        jobs = [(key, pool.submit(paint_costume, gear['', key[1]],
                                  os.path.join(work, 'paint', f'{"+".join(key[1])}-{key[2]}', CHAR), key[2], key[1]))
                for key in skin_kit.combinations(SETS, PALETTES)]
        for key, job in jobs:
            path = job.result()
            kit.add(*key, {CHAR: path, **rest[key[2], 'ofuda' in key[1]].result()})
            if path.startswith(os.path.join(work, 'paint')):
                os.remove(path)
            print(f'{len(kit.builds)}/{len(jobs)}', key, f'{len(kit.pool.data) / 2**20:.0f} МБ', flush=True)
        steps = {ids: path for (_, ids), path in gear.items()}
        pictures = os.path.join(work, 'art')
        art = pool.submit(quiet, raiden_art.build, pictures, steps, tuple(i.id for i in ITEMS),
                          tuple(p.id for p in PALETTES), s1.SET_ID).result()
    meta = kit.finish(art, pictures)
    if not keep:
        shutil.rmtree(work)
    return meta


if __name__ == '__main__':
    build(keep='--keep' in sys.argv)
