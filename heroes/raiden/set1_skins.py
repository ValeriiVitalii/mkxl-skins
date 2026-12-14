"""Пункты меню турнирного Рейдена: «Набор 1 «Страж грозы»» на родных цветах и поверх каждой расцветки.

Как у Тремора (heroes/tremor/research/real-skin/druza_skins.py): в меню только пункты набора, расцветки
paint_raiden_tournament.py сами по себе туда не идут. Экипировка собирается из кода набора
(research/raiden-gear/gear_tests.py, «all»), расцветка ложится поверх неё: сначала геометрия, потом краска.
Экипировка меняет три пакета: CHAR_Raiden_B, Char_Raiden_B_ScriptAssets (белые талисманы на шляпе Повелителя
бурь) и UI_PS_RAIDEN_SCRIPTASSETS (те же талисманы на экране выбора). Расцветка красит все три, и основа у каждого —
пакет экипировки, иначе пропадёт её часть.
У расцветок всегда включены кромка вспышек и лёд в цвет молний во всех костюмах (--red-ice): 10.12 в игре так
стали красными и призрак телепорта, и полоса по телу «Багрового монаха». Молнии экрана выбора расцветка красит
сама; у строки «По умолчанию» экран выбора — экипировки, без перекраски.

Превью — только снимки из игры (docs/skin-pitfalls.md, раздел 11): heroes/raiden/skins/previews/<id>/preview_both.jpg, оба
бойца зеркального боя (tools/make_preview.py --both). Нет снимков — нет превью, окно покажет заглушку.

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

import numpy as np  # noqa: E402
from PIL import Image, ImageFilter  # noqa: E402

import paint_raiden_tournament as r  # noqa: E402  (добавляет tools/ в путь импорта)
import gear_lib  # noqa: E402
import gear_tests  # noqa: E402
import make_preview  # noqa: E402
import mkx_material as mm  # noqa: E402
import mkx_hvs  # noqa: E402
import mkx_package  # noqa: E402
import skinpatch  # noqa: E402

BUILD = os.path.join(HERE, 'build', 'set1-skins')
PREVIEWS = os.path.join(HERE, 'skins', 'previews')
HERO_ID, HERO_TITLE = 'Raiden', 'Рейден'
COSTUME, COSTUME_TITLE = 'B', 'Турнирный'   # без подписи окно пишет «Костюм B»
SET_ID, SET_TITLE = 'set1', 'Набор 1 «Страж грозы»'
DEFAULT_PALETTE, DEFAULT_TITLE = 'default', 'По умолчанию'
PALETTES = ('crimson', 'violet')     # ключи r.SKINS, в порядке строк меню
CHAR = 'CHAR_Raiden_B'
SCRIPT = 'Char_Raiden_B_ScriptAssets'
DIFF, _, PMSK = gear_lib.TEXTURES
TRIMMED = ('pads', 'bracers', 'shins')      # предметы с соломенной отделкой
# Пробные строки: расцветка с правкой поверх (поля r.Skin), в меню рядом со строками набора. В игру — только по
# просьбе пользователя; когда он выберет, правка переезжает в r.SKINS, а строка отсюда удаляется.
# Запись: ключ -> (ключ r.SKINS, подпись, {поле r.Skin: значение}).
TRIALS = {}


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


def trial_items():
    """Пробные строки TRIALS: id с «-test-», та же расцветка набора с правкой."""
    rows = {item.palette: item for item in items()}
    out = []
    for key, (palette, label, change) in TRIALS.items():
        base = rows[f'raiden-{palette}']
        palette_title = f'{base.palette_title}: {label} (тест)'
        skin = dataclasses.replace(base.skin, id=f'raiden-{palette}-{SET_ID}-test-{key}',
                                   title=f'{SET_TITLE} — {palette_title}', **change)
        out.append(Item(skin.id, f'raiden-{palette}-test-{key}', palette_title, skin))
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
    for name in make_preview.NAMES:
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


def gear_packages(root):
    """Пакеты экипировки «all» {имя пакета: путь}, собранные в root."""
    return {CHAR: gear_tests.build_steps('all', root=root), SCRIPT: gear_tests.script_package('all', root=root),
            r.SELECT: gear_tests.ui_package('all', root=root)}


def straw_texels(pkg, gear=TRIMMED):
    """bool[2048, 2048]: соломенная отделка (шнуры, кант, стежки, бляха) на наплечниках, наручах и поножах —
    тёплые точки секций кимоно и обмоток на слое PRIMARY (Pmsk.B < 128), с разгоном краски в пустое место атласа.
    gear — какие из TRIMMED надеты: у них отделка обязана найтись."""
    tex = gear_lib.read_textures(pkg, [DIFF, PMSK])
    diff, pmsk = (np.asarray(tex[n].convert('RGBA')).astype(int) for n in (DIFF, PMSK))
    body, hat = gear_lib.Edit.load(pkg, gear_lib.BODY), gear_lib.Edit.load(pkg, gear_lib.HAT)
    size = diff.shape[0]
    kimono, wraps, *other = (gear_lib.texel_mask(body.UV[:, :2], body.tris[gear_lib.section_rows(body, i)], size)
                             for i in range(5))
    other = np.any(other, axis=0) | gear_lib.texel_mask(hat.UV[:, :2], hat.tris, size)
    warm = (diff[..., 0] > diff[..., 2] + r.WARM) & (pmsk[..., 2] < 128)
    for name, mask, worn in (('наплечников', kimono, 'pads' in gear),
                             ('наручей и поножей', wraps, 'bracers' in gear or 'shins' in gear)):
        if worn and not (warm & mask).any():
            raise ValueError(f'в пакете нет соломенной отделки {name}: экипировка не собрана')
    own = warm & (kimono | wraps)
    near = Image.fromarray(own.astype('u1') * 255).filter(ImageFilter.MaxFilter(2 * r.PADS_BLEED + 1))
    return own | warm & ~other & (np.asarray(near) > 0)


def red_option_pads(src, dst, gear=TRIMMED):
    """Родные цвета, второй игрок: наплечники того же красного, что его наручи, отделка наплечников, наручей и
    поножей соломенная, как у первого (решения пользователя 14.12.2026). Пластины у всех вещей нарисованы одной
    краской, а наручи красным делает сама игра — оттенком PRIMARY у RA_B1_Cloth2_AP_MIC. Он же ставится на слой PRIMARY
    у RA_B1_Cloth1_AP_MIC, где лежат только наплечники. Под отделкой Pmsk.B = 128 — краска атласа без оттенка.
    Первого игрока правка не касается: оттенков у его материалов нет. gear — какие из TRIMMED надеты."""
    pkg = mkx_package.Package.load(src)
    straw = straw_texels(pkg, gear)
    pmsk = np.asarray(gear_lib.read_textures(pkg, [PMSK])[PMSK].convert('RGBA')).copy()
    pmsk[straw, 2] = 128
    blocks = gear_lib.write_textures(pkg, {PMSK: Image.fromarray(pmsk)})[PMSK]
    report = [f'{PMSK}: отделка без оттенка, точек {int(straw.sum())}, блоков BC7 {blocks}']
    if 'pads' not in gear:
        pkg.save(dst, target_size=os.path.getsize(src))
        return report
    bracers = {**mm.vector_params(pkg, 'RA_B1_Cloth2_AP_MIC'), **mm.scalar_params(pkg, 'RA_B1_Cloth2_AP_MIC')}
    values = {k: bracers[k] for k in ('PRIMARY_AlbedoTint', 'PRIMARY_AlbedoTintDesaturate')}
    r.set_params(pkg, 'RA_B1_Cloth1_AP_MIC', values)
    pkg.save(dst, target_size=os.path.getsize(src))
    return [f'RA_B1_Cloth1_AP_MIC: {values} — как у наручей второго игрока'] + report


def build_item(item, gear, out=BUILD):
    """Пункт <out>/menu/<id>/: пакеты экипировки gear {имя: путь}, поверх — расцветка item.skin. Возвращает
    (skin.json, отчёт)."""
    work = os.path.join(out, 'paint', item.id)
    os.makedirs(work, exist_ok=True)
    built, report = {}, {}
    if item.skin is None:
        built = {**gear, CHAR: os.path.join(work, CHAR + '.xxx')}
        report[CHAR] = red_option_pads(gear[CHAR], built[CHAR])
    for name in r.painters(item.skin) if item.skin else ():
        src = gear.get(name, os.path.join(r.BACKUP, name + '.xxx'))
        built[name] = os.path.join(work, name + '.xxx')
        report[name] = r.paint_package(src, built[name], name, item.skin)
    meta = pack(os.path.join(out, 'menu', item.id), item, built)
    shutil.rmtree(os.path.dirname(work))  # промежуточные пакеты весят сотни мегабайт
    return meta, report


def build(out=BUILD, gear=None):
    """Все пункты набора и пробные строки. gear — готовые пакеты экипировки {имя: путь} (иначе собираются в
    <out>/gear/). Папки в menu/, которых нет среди пунктов, удаляются: в меню не остаётся снятых пунктов."""
    if gear is None:
        gear = gear_packages(os.path.join(out, 'gear'))
    rows = items() + trial_items()
    results = [build_item(item, gear, out) for item in rows]
    menu = os.path.join(out, 'menu')
    keep = {item.id for item in rows}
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
