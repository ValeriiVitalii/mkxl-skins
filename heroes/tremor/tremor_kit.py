"""Комплект Тремора для переключателя: предметы «Набора 1» по одному и расцветки костюма.

Что такое комплект — tools/skin_kit.py. Здесь — чем Тремор отличается: сначала идёт расцветка (её пакеты — готовые
скины tools/dist/Skins), потом предметы, потому что камень и кристаллы они берут из красок костюма. Полный набор выходит
байт в байт таким же, как у прежних пунктов research/real-skin/druza_skins.py, проверенных в игре.

Запуск из корня репозитория: .venv/bin/python heroes/tremor/tremor_kit.py  ->  heroes/tremor/build/kit/menu/tremor-a/.
Нужно около 10 ГБ места на время сборки. Папку игры скрипт не трогает: комплект ставит tools/install_switcher.sh.
"""
import contextlib
import io
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RESEARCH = os.path.join(HERE, 'research', 'real-skin')
GEAR = os.path.join(HERE, '..', 'raiden', 'research', 'raiden-gear')      # проверка меша, годная для любого героя
for _path in (GEAR, RESEARCH):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import druza_skins as ds  # noqa: E402  (добавляет tools/ в путь импорта)
import build_druza  # noqa: E402
import build_set1_belt  # noqa: E402
import gear_lib  # noqa: E402
import tremor_art  # noqa: E402
import skin_kit  # noqa: E402
from skin_kit import Item, Palette, Set  # noqa: E402

BUILD = os.path.join(HERE, 'build', 'kit')
BACKUP = os.path.join(ds.ROOT, 'backup')
KIT_ID = 'tremor-a'
MESH = 'Tremor_A'
META = {'id': KIT_ID, 'title': 'Тремор, основной', 'hero_id': ds.HERO_ID, 'hero_title': ds.HERO_TITLE,
        'costume': 'A', 'costume_title': 'Основной'}
# Порядок — порядок слоёв сборки (druza_skins.build_variant) и порядок карточек в окне.
ITEMS = (Item('druza', 'Наплечники «Друза»', 'Кристаллы и чешуя'),
         Item('belt', 'Пояс и наколенники', 'Пластина и два щитка на коленях'),
         Item('mask', 'Каменная маска', 'Закрывает низ лица'),
         # Щитки рисуются камнем плиты «Друзы»: без неё их развёртка попадает в пустое место атласа.
         Item('back', 'Щитки на спине', 'Только вместе с «Друзой»', needs=('druza',)),
         Item('arms', 'Предплечья', 'Каменные пластины и кулаки'))
SETS = (Set(ds.SET_ID, ds.SET_TITLE, ITEMS),)
# id расцветки — её скин в tools/dist/Skins без 'tremor-'.
PALETTES = (Palette(skin_kit.DEFAULT, 'Стандартная', ('#9b8a6c', '#5a4632', '#45d8a8')),
            Palette('blood-crystal', 'Кровавый кристалл', ('#3a3a40', '#c01820', '#ff6a2a')),
            Palette('shinnok-amethyst', 'Порча Шиннока, аметист', ('#34343c', '#8a2be2', '#b98cff')))


def variants(work):
    """{расцветка: druza_skins.Variant} с восстановленными из патчей основами."""
    found = {v.base['id'].removeprefix('tremor-') if v.base else skin_kit.DEFAULT: v for v in ds.variants(out=work)}
    if set(found) != {p.id for p in PALETTES}:
        raise ValueError(f'в {ds.DIST} расцветки {sorted(found)}, а в комплекте {[p.id for p in PALETTES]}')
    return found


def step(item, dst, src, palette):
    with contextlib.redirect_stdout(io.StringIO()):
        if item == 'druza':
            build_druza.main(dst, base=src, crystal_rgb=CRYSTALS[palette])
        elif item == 'belt':
            build_set1_belt.build(dst, base=src)
        else:
            ds.layer_build(item)(dst, src)
    shutil.rmtree(os.path.join(os.path.dirname(dst), 'textures'), ignore_errors=True)
    errs = gear_lib.structure_errors(dst, (MESH,))
    if errs:
        raise ValueError(f'{dst}: меш испорчен: ' + '; '.join(errs))


def paint_rest(work, variant):
    """Остальные пакеты расцветки, как их ставит её скин: {файл: путь}."""
    out = {}
    for file in (variant.base or {}).get('packages', {}):
        if file != ds.CHAR:
            out[file] = os.path.join(work, 'rest', variant.id, file)
            os.makedirs(os.path.dirname(out[file]), exist_ok=True)
            with open(out[file], 'wb') as f:
                f.write(ds.skin_file(ds.DIST, variant.base, file))
    return out


CRYSTALS = {}


def set_crystals(crystals):
    CRYSTALS.update(crystals)


def build(out=BUILD, keep=False):
    """Папка комплекта <out>/menu/tremor-a. keep оставляет промежуточные пакеты в <out>/work."""
    work = os.path.join(out, 'work')
    if os.path.isdir(work):
        shutil.rmtree(work)
    kit = skin_kit.Kit(os.path.join(out, 'menu', KIT_ID), META, SETS, PALETTES, BACKUP)
    looks = variants(work)
    crystals = {palette: v.crystal for palette, v in looks.items()}
    pictures = os.path.join(work, 'art')
    with skin_kit.workers(set_crystals, crystals) as pool:
        gear = skin_kit.build_tree(os.path.join(work, 'gear'), ds.CHAR, ITEMS,
                                   {palette: v.base_path for palette, v in looks.items()}, step, pool)
        art = pool.submit(tremor_art.build, pictures, gear, tuple(i.id for i in ITEMS),
                          tuple(p.id for p in PALETTES), ds.SET_ID)
        rest = {palette: paint_rest(work, v) for palette, v in looks.items()}
        for key in skin_kit.combinations(SETS, PALETTES):
            kit.add(*key, {ds.CHAR: gear[key[2], key[1]], **rest[key[2]]})
            print(len(kit.builds), key, f'{len(kit.pool.data) / 2**20:.0f} МБ', flush=True)
        meta = kit.finish(art.result(), pictures)
    if not keep:
        shutil.rmtree(work)
    return meta


if __name__ == '__main__':
    build(keep='--keep' in sys.argv)
