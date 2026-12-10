"""Пункты меню турнирного Рейдена: «Набор 1 «Страж грозы»» на родных цветах и поверх каждой расцветки.

Как у Тремора (heroes/tremor/research/real-skin/druza_skins.py): в меню только пункты набора, расцветки
paint_raiden_tournament.py сами по себе туда не идут. Экипировка собирается из кода набора
(research/raiden-gear/gear_tests.py, «all»), расцветка ложится поверх неё: сначала геометрия, потом краска.
У расцветок всегда включены кромка вспышек и лёд в цвет молний во всех костюмах (--red-ice): 10.12 в игре так
стали красными и призрак телепорта, и полоса по телу «Багрового монаха». Экран выбора (UI_PS_RAIDEN_SCRIPTASSETS)
расцветка красит сама, у строки «По умолчанию» он родной.

Превью — только снимки из игры (docs/skin-pitfalls.md, раздел 11): heroes/raiden/skins/previews/<id>/preview.jpg и
preview_option.jpg. Нет снимков — нет превью, окно покажет заглушку.

Запуск из корня репозитория: .venv/bin/python heroes/raiden/set1_skins.py  ->  heroes/raiden/build/set1-skins/menu/.
Папку игры скрипт не трогает: пункты ставит tools/install_switcher.sh или переключатель.
"""
import dataclasses
import hashlib
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
GEAR = os.path.join(HERE, 'research', 'raiden-gear')
for _path in (HERE, GEAR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import paint_raiden_tournament as r  # noqa: E402  (добавляет tools/ в путь импорта)
import gear_lib  # noqa: E402
import gear_tests  # noqa: E402
import mkx_hvs  # noqa: E402
import skinpatch  # noqa: E402

BUILD = os.path.join(HERE, 'build', 'set1-skins')
PREVIEWS = os.path.join(HERE, 'skins', 'previews')
HERO_ID, HERO_TITLE = 'Raiden', 'Рейден'
COSTUME, COSTUME_TITLE = 'B', 'Турнирный'   # без подписи окно пишет «Костюм B»
SET_ID, SET_TITLE = 'set1', 'Набор 1 «Страж грозы»'
DEFAULT_PALETTE, DEFAULT_TITLE = 'default', 'По умолчанию'
PALETTES = ('crimson', 'violet')     # ключи r.SKINS, в порядке строк меню
CHAR = 'CHAR_Raiden_B'


@dataclasses.dataclass
class Item:
    id: str
    palette: str
    palette_title: str
    skin: object = None              # r.Skin расцветки; None — родные цвета

    @property
    def title(self):
        return f'{SET_TITLE} — {self.palette_title}'


def items():
    out = [Item(f'raiden-{SET_ID}', DEFAULT_PALETTE, DEFAULT_TITLE)]
    for key in PALETTES:
        base = r.SKINS[key]
        palette_title = base.title.replace(' (тест)', '')
        skin = dataclasses.replace(base, id=f'raiden-{key}-{SET_ID}', title=f'{SET_TITLE} — {palette_title}',
                                   edge=True, red_ice=True)
        out.append(Item(skin.id, f'raiden-{key}', palette_title, skin))
    return out


def _read(path):
    with open(path, 'rb') as f:
        return f.read()


def pack(out_dir, item, built, previews=PREVIEWS):
    """Папка пункта переключателя из собранных пакетов built {имя пакета: путь к .xxx}.

    Каждый пакет: размер и хеш окон проверки при запуске как у оригинала, сводка и таблицы те же, патч
    воспроизводит файл. Папка пишется рядом и подменяет старую только целиком, skin.json — последним."""
    tmp = out_dir + '.tmp'
    if os.path.isdir(tmp):
        shutil.rmtree(tmp)
    os.makedirs(tmp)
    packages = {}
    for name, path in built.items():
        orig_path = os.path.join(r.BACKUP, name + '.xxx')
        orig, res = _read(orig_path), _read(path)
        mkx_hvs.check(orig, res, name)
        if gear_lib.tables(path) != gear_lib.tables(orig_path):
            raise ValueError(f'{name}: изменены сводка или таблицы имён, импортов, экспортов — игра не запустится')
        patch = skinpatch.make_patch(orig, res)
        if skinpatch.apply_patch(orig, patch) != res:
            raise ValueError(f'{name}: патч не воспроизводит пакет')
        with open(os.path.join(tmp, name + '.patch'), 'wb') as f:
            f.write(patch)
        packages[name + '.xxx'] = {'size': len(orig), 'original_sha256': hashlib.sha256(orig).hexdigest(),
                                   'result_sha256': hashlib.sha256(res).hexdigest(), 'patch': name + '.patch'}
    for name in ('preview.jpg', 'preview_option.jpg'):
        frame = os.path.join(previews, item.id, name)
        if os.path.isfile(frame):
            shutil.copyfile(frame, os.path.join(tmp, name))
    # С расцветкой в пункте и пакеты костюмов A, C, I (копии вспышек): костюм окну надо назвать явно.
    meta = {'format': 1, 'id': item.id, 'title': item.title, 'hero_id': HERO_ID, 'hero_title': HERO_TITLE,
            'costume': COSTUME, 'costume_title': COSTUME_TITLE, 'set': SET_ID, 'set_title': SET_TITLE,
            'palette': item.palette, 'palette_title': item.palette_title, 'packages': packages}
    with open(os.path.join(tmp, 'skin.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir)
    os.replace(tmp, out_dir)
    return meta


def build_item(item, gear, out=BUILD):
    """Пункт <out>/menu/<id>/: пакет экипировки gear, поверх — расцветка item.skin. Возвращает (skin.json, отчёт)."""
    if item.skin is None:
        return pack(os.path.join(out, 'menu', item.id), item, {CHAR: gear}), {}
    work = os.path.join(out, 'paint', item.id)
    os.makedirs(work, exist_ok=True)
    built, report = {}, {}
    for name in r.painters(item.skin):
        src = gear if name == CHAR else os.path.join(r.BACKUP, name + '.xxx')
        built[name] = os.path.join(work, name + '.xxx')
        report[name] = r.paint_package(src, built[name], name, item.skin)
    meta = pack(os.path.join(out, 'menu', item.id), item, built)
    shutil.rmtree(os.path.dirname(work))  # промежуточные пакеты весят сотни мегабайт
    return meta, report


def build(out=BUILD, gear=None):
    """Все пункты набора. gear — готовый пакет экипировки (иначе собирается в <out>/gear/). Папки в menu/, которых
    нет среди пунктов, удаляются: в меню не остаётся снятых пунктов."""
    if gear is None:
        gear = gear_tests.build_steps('all', root=os.path.join(out, 'gear'))
    results = [build_item(item, gear, out) for item in items()]
    menu = os.path.join(out, 'menu')
    keep = {item.id for item in items()}
    for name in sorted(os.listdir(menu)):
        if name not in keep:
            shutil.rmtree(os.path.join(menu, name))
    return results


def main():
    for meta, report in build():
        print(f'{meta["id"]}: {meta["title"]} ({len(meta["packages"])} пакетов)')
        for name, lines in report.items():
            print(f'  {name}')
            for line in lines:
                print(f'    {line}')


if __name__ == '__main__':
    main()
