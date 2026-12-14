"""Пункт меню «Набора 1» Рейдена — весь набор (all), плюс общий лист «до / после» рядом с эскизом. Каждая вещь
по-прежнему собирается и отдельно, в build/steps/<ключ>/: оттуда берутся маски и проверки, но в меню отдельных вещей
нет (решение пользователя 10.12.2026). Гребень-молния (gear_crest) и пробы запасного слоя в меню больше не входят: гребень заменён опалённой
шляпой, а запасной слой в игре у второго игрока красный.

Пункт — слои «пакет -> пакет» по очереди от оригинала; промежуточные пакеты лежат в build/steps/<ключ>/<n>-<слой>/,
папка переключателя — build/menu/raiden-gear-<ключ>/ (gear_lib.pack_item), только для ключей MENU. У «all» с 10.12.2026
второй пакет — Char_Raiden_B_ScriptAssets.xxx с белыми талисманами на шляпе Повелителя бурь (gear_ofuda3): его слои —
SCRIPT_ITEMS, пакеты — в build/script-steps/<ключ>/, отдаёт его script_package. Третий пакет — UI_PS_RAIDEN_SCRIPTASSETS.xxx
с теми же талисманами на копии шляпы для экрана выбора бойца: слои UI_ITEMS, пакеты — в build/ui-steps/<ключ>/, отдаёт
ui_package. build_steps по-прежнему отдаёт только CHAR_Raiden_B.xxx, script_package — только Char_Raiden_B_ScriptAssets.xxx
(на них опирается сборка расцветок).

Запуск: ../../../../.venv/bin/python gear_tests.py [ключи]  ->  сборки в build/steps/ (без ключей — все), пункт меню для all, маски вещей из
отдельных пунктов — в build/masks/ (только отсюда: сборки из тестов пишут маску рядом со своим пакетом), при сборке
«all» ещё общий лист img/set1_all_build.jpg и листы шляпы Повелителя бурь img/set1_trait3_ofuda_build.jpg (бой) и
img/set1_trait3_ofuda_ui_build.jpg (экран выбора). Папки raiden-gear-* в build/menu/, которых нет в MENU, удаляются
"""
import functools
import os
import shutil
import sys

import numpy as np
from PIL import Image

import gear_belt
import gear_bracers
import gear_hat as gh
import gear_lib as gl
import gear_ofuda
import gear_ofuda3
import gear_pads
import gear_scorch
import gear_shins

ID_PREFIX = 'raiden-gear-'
TITLE_PREFIX = 'Рейден — тест: '
SHEET = os.path.join(gl.IMG, 'set1_all_build.jpg')

MODULES = {'pads': gear_pads, 'bracers': gear_bracers, 'shins': gear_shins, 'belt': gear_belt,
           'ofuda': gear_ofuda, 'scorch': gear_scorch}
SET = tuple(MODULES)      # порядок слоёв в «all»

ITEMS = {
    'pads': ('наплечники', (('pads', gear_pads.build),)),
    'bracers': ('наручи', (('bracers', gear_bracers.build),)),
    'shins': ('поножи', (('shins', gear_shins.build),)),
    'belt': ('пояс-жгут и бумажные молнии', (('belt', gear_belt.build),)),
    'ofuda': ('талисманы на шляпе', (('ofuda', gear_ofuda.build),)),
    'scorch': ('шляпа, опалённая молниями', (('scorch', gear_scorch.build),)),
    'all': ('весь набор', tuple((k, MODULES[k].build) for k in SET)),
}
MENU = ('all',)
# слои второго пакета пункта (Char_Raiden_B_ScriptAssets.xxx); у пунктов без записи второго пакета нет
SCRIPT_ITEMS = {'all': (('ofuda3', gear_ofuda3.build),)}
SCRIPT_MESHES = (gear_ofuda3.HAT,)
# слои третьего пакета (UI_PS_RAIDEN_SCRIPTASSETS.xxx, экран выбора): та же вещь на копии шляпы, что во втором
UI_ITEMS = {'all': (('ofuda3', functools.partial(gear_ofuda3.build, orig=gl.UI_ORIG)),)}
UI_MESHES = SCRIPT_MESHES

# Маски вещей могут делить только кайму разгона краски в пустое место атласа шириной не больше блока BC7
BLEED_TOLERANCE = 4         # точек атласа 2048
BC7_NOISE = 16              # единиц канала: перекодирование соседних точек в блоке BC7 меняет их не больше

# Порядок слоёв. Меши и Pmsk от него не зависят байт в байт, верхний уровень Diff и Norm под рисуемыми треугольниками —
# точка в точку. Уровни мельче — нет: write_blocks (общий с Тремором, не правится) кладёт в блок уровня точную краску
# только текущей вещи, а остальные точки блока берёт уже сжатыми, вместе с краской вещи, записанной раньше. Блоки
# уровней, где сходится краска двух вещей, есть на уровнях от 4 до 512 точек, и вход кодера зависит от порядка.
# Разница под рисуемыми треугольниками: цвет (RGB Diff и Norm) — до 33 единиц (уровень 256 у наплечников и
# талисманов); затенение в A у Diff — до 60 в трёх точках уровня 256 и одной точке уровня 16 у пояса с наплечниками:
# у соломы пояса резкие канавки в A (до 0,42 яркости), а альфа в BC7 сжимается грубее цвета. В игре — доли процента
# на дальних мипах
ORDER_MIP_UNITS = 40        # единиц канала RGB: допуск на уровнях ниже верхнего, с запасом к 33
ORDER_MIP_ALPHA_UNITS = 72  # единиц канала A: то же для альфы, с запасом к 60
# соседи с общими блоками; талисманы и шляпа — оба на шляпе, шляпа с наплечниками — соседи в атласе (щель до 8 точек)
ORDER_PAIRS = (('pads', 'ofuda'), ('shins', 'belt'), ('ofuda', 'scorch'), ('scorch', 'pads'), ('belt', 'pads'))

# Общий лист
# эскиз набора с опалённой шляпой вместо гребня: img/set1_hat_options.jpg, «Вариант 2: опалённая — камера первого
# игрока» (кадр 600 × 820, третья строка), точки
SKETCH = gear_scorch.MOCK
SKETCH_BOX = (0, 1838, 600, 2658)
CELL = (600, 820)                           # точек
FULL = dict(center=(0, 0, 112), scale=3.4)  # см, точек на см: от −9 до 233 см по высоте
UPPER = dict(center=(0, 0, 165), scale=6.0)
HAT_CLOSE = dict(center=(-6, 6, 200), scale=11.0)
P1 = dict(yaw=gh.P1_VIEW['yaw'], pitch=gh.P1_VIEW['pitch'])


def item_id(key):
    return ID_PREFIX + key


def item_title(key):
    return TITLE_PREFIX + ITEMS[key][0]


def build_layers(layers, steps, base=gl.ORIG, file=gl.CHAR):
    """Слои по очереди от base; пакет слоя n — <steps>/<n>-<имя>/<file>. Возвращает последний пакет."""
    if os.path.isdir(steps):
        shutil.rmtree(steps)
    cur = base
    for n, (name, fn) in enumerate(layers, 1):
        cur = fn(os.path.join(steps, f'{n}-{name}', file), cur)
    return cur


def final_package(key, root=gl.BUILD, sub='steps', file=gl.CHAR):
    """Пакет file последнего слоя пункта в <root>/<sub>/<ключ>/."""
    steps = os.path.join(root, sub, key)
    last = max(os.listdir(steps), key=lambda d: int(d.split('-', 1)[0]))
    return os.path.join(steps, last, file)


def build_steps(key, root=gl.BUILD, base=gl.ORIG):
    """Слои пункта в <root>/steps/<ключ>/ с проверкой меша. Возвращает последний пакет."""
    _, layers = ITEMS[key]
    built = build_layers(layers, os.path.join(root, 'steps', key), base)
    errs = gl.structure_errors(built)
    if errs:
        raise ValueError(f'{built}: меш испорчен, пункт не собран: ' + '; '.join(errs))
    return built


def final_script_package(key, root=gl.BUILD):
    """Второй пакет пункта (последний слой в <root>/script-steps/<ключ>/)."""
    return final_package(key, root, 'script-steps', gl.SCRIPT)


def final_ui_package(key, root=gl.BUILD):
    """Третий пакет пункта (последний слой в <root>/ui-steps/<ключ>/)."""
    return final_package(key, root, 'ui-steps', gl.UI)


def _extra_package(items, meshes, sub, file, key, root, base):
    """Пакет file со слоями items[key] от base в <root>/<sub>/<ключ>/, с проверкой мешей meshes. Возвращает путь к
    пакету; у пункта без такого пакета — None."""
    if key not in items:
        return None
    built = build_layers(items[key], os.path.join(root, sub, key), base, file)
    errs = gl.structure_errors(built, meshes)
    if errs:
        raise ValueError(f'{built}: меш испорчен, пункт не собран: ' + '; '.join(errs))
    return built


def script_package(key='all', root=gl.BUILD, base=gl.SCRIPT_ORIG):
    """Второй пакет пункта: Char_Raiden_B_ScriptAssets.xxx со слоями SCRIPT_ITEMS[key] от base, в
    <root>/script-steps/<ключ>/, с проверкой меша шляпы. Возвращает путь к пакету; у пункта без второго пакета — None."""
    return _extra_package(SCRIPT_ITEMS, SCRIPT_MESHES, 'script-steps', gl.SCRIPT, key, root, base)


def ui_package(key='all', root=gl.BUILD, base=gl.UI_ORIG):
    """Третий пакет пункта: UI_PS_RAIDEN_SCRIPTASSETS.xxx (экран выбора) со слоями UI_ITEMS[key] от base, в
    <root>/ui-steps/<ключ>/, с проверкой меша шляпы. Возвращает путь к пакету; у пункта без третьего пакета — None."""
    return _extra_package(UI_ITEMS, UI_MESHES, 'ui-steps', gl.UI, key, root, base)


def build_item(key, root=gl.BUILD, base=gl.ORIG):
    """Пункт переключателя <root>/menu/raiden-gear-<ключ>/ из слоёв пункта (и второго и третьего пакетов, если они
    есть). Возвращает папку пункта."""
    built = build_steps(key, root, base)
    script, ui = script_package(key, root), ui_package(key, root)
    if script and ui:
        errs = gear_ofuda3.ui_mismatches(script, ui)
        if errs:
            raise ValueError(f'{ui}: на экране выбора не та вещь, что в бою, пункт не собран: ' + '; '.join(errs))
    out = os.path.join(root, 'menu', item_id(key))
    # старый пункт убирается только после удачной сборки: при ошибке в меню не останется полупустой папки
    if os.path.isdir(out):
        shutil.rmtree(out)
    more = [(o, b) for o, b in ((gl.SCRIPT_ORIG, script), (gl.UI_ORIG, ui)) if b]
    gl.pack_item(out, item_id(key), item_title(key), built, more=more)
    return out


def mask_path(key, root=gl.BUILD):
    """Маска вещи из её отдельного пункта: сборка кладёт её рядом с пакетом слоя."""
    return os.path.join(os.path.dirname(final_package(key, root)), f'{key}.png')


def item_masks(root=gl.BUILD):
    """Маски шести вещей (bool 2048²) в порядке SET — из отдельных пунктов, собранных в <root>."""
    out = {}
    for key in SET:
        path = mask_path(key, root)
        if not os.path.exists(path):
            raise FileNotFoundError(f'{path}: маски нет — сначала соберите пункт {key}')
        out[key] = np.asarray(Image.open(path).convert('L')) > 127
    return out


def publish_masks(keys=SET, root=gl.BUILD):
    """Маски вещей keys в общий build/masks/ (их читает сессия расцветок). Пишет только обычная сборка пунктов."""
    os.makedirs(gl.MASKS, exist_ok=True)
    return [shutil.copyfile(mask_path(key, root), os.path.join(gl.MASKS, f'{key}.png')) for key in keys]


# --- общий лист ---

def _sketch_cell():
    img = Image.open(SKETCH).convert('RGB').crop(SKETCH_BOX)
    img.thumbnail(CELL, Image.LANCZOS)
    cell = Image.new('RGB', CELL, (24, 26, 32))
    cell.paste(img, ((CELL[0] - img.width) // 2, (CELL[1] - img.height) // 2))
    return cell


def _shot(model, yaw, pitch=0.0, center=FULL['center'], scale=FULL['scale'], pose=None):
    # gh.hat_shot отражает кадр: рендер gear_lib правосторонний, а UE3 — левосторонний (вывод задачи 5)
    return gh.hat_shot(model, yaw, pitch=pitch, center=center, scale=scale, pose=pose, size=CELL)


def render_sheet(base, built, path=SHEET):
    """Лист «до / после» для пункта «all» рядом с эскизом; все кадры отражены, как в игре."""
    a, b = gl.Model(base), gl.Model(built)
    pairs = [('спереди', dict(yaw=0.0)), ('3/4', dict(yaw=0.75)), ('сзади', dict(yaw=np.pi)),
             ('как с камеры первого игрока', dict(P1))]
    cells = [(_sketch_cell(), 'Эскиз: набор с опалённой шляпой')]
    for label, kw in pairs:
        cells += [(_shot(a, **kw), f'До: {label}'), (_shot(b, **kw), f'После: {label}')]
    after = [('камера первого игрока, верх', dict(P1, **UPPER)),
             ('руки вверх', dict(yaw=0.35, center=(0, 0, 125), scale=3.1, pose=gl.POSES['arms_up'])),
             ('руки вниз', dict(yaw=0.35, pose=gl.POSES['arms_down'])),
             ('сгиб локтей и коленей', dict(yaw=0.9, pose=gl.POSES['bend'])),
             ('шляпа сзади справа', dict(yaw=gh.BACK_RIGHT, **HAT_CLOSE)),
             ('сбоку (справа)', dict(yaw=-np.pi / 2))]
    cells += [(_shot(b, **kw), f'После: {label}') for label, kw in after]
    title = 'Набор 1 «Страж грозы»: весь набор (пункт all), до / после; кадры отражены — как в игре'
    return gl.sheet(cells, 5, path, title)


def prune_menu(root=gl.BUILD):
    """Удаляет из <root>/menu/ папки raiden-gear-*, которых нет в MENU (снятые пункты). Возвращает удалённые."""
    menu = os.path.join(root, 'menu')
    if not os.path.isdir(menu):
        return []
    keep = {item_id(k) for k in MENU}
    gone = [os.path.join(menu, d) for d in sorted(os.listdir(menu)) if d.startswith(ID_PREFIX) and d not in keep]
    for path in gone:
        shutil.rmtree(path)
    return gone


def main(keys):
    keys = list(keys) or list(ITEMS)
    unknown = [k for k in keys if k not in ITEMS]
    if unknown:
        raise SystemExit(f'нет таких пунктов: {", ".join(unknown)}; есть: {", ".join(ITEMS)}')
    for path in prune_menu():
        print(f'удалён снятый пункт {path}')
    for key in keys:
        if key in MENU:
            print(f'{item_id(key)}: {item_title(key)} -> {build_item(key)}')
        else:
            print(f'{key}: слои -> {build_steps(key)}')
    own = [k for k in SET if k in keys]
    if own:
        print('маски:', ', '.join(publish_masks(own)))
    if 'all' in keys:
        print(f"лист: {render_sheet(gl.ORIG, final_package('all'))}")
        print('лист шляпы Повелителя бурь: ' + gear_ofuda3.render_sheet(
            gl.SCRIPT_ORIG, final_script_package('all'), body_before=gl.ORIG, body_after=final_package('all')))
        print('лист шляпы на экране выбора: ' + gear_ofuda3.render_sheet(
            gl.UI_ORIG, final_ui_package('all'), gear_ofuda3.UI_SHEET, body_before=gl.ORIG,
            body_after=final_package('all'), views=gear_ofuda3.UI_VIEWS, title=gear_ofuda3.UI_TITLE))


if __name__ == '__main__':
    main(sys.argv[1:])
