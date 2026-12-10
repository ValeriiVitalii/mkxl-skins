"""Пункт меню «Набора 1» Рейдена — весь набор (all), плюс общий лист «до / после» рядом с эскизом. Каждая вещь
по-прежнему собирается и отдельно, в build/steps/<ключ>/: оттуда берутся маски и проверки, но в меню отдельных вещей
нет (решение пользователя 10.12.2026). Гребень-молния (gear_crest) и пробы запасного слоя в меню больше не входят: гребень заменён опалённой
шляпой, а запасной слой в игре у второго игрока красный.

Пункт — слои «пакет -> пакет» по очереди от оригинала; промежуточные пакеты лежат в build/steps/<ключ>/<n>-<слой>/,
папка переключателя — build/menu/raiden-gear-<ключ>/ (gear_lib.pack_item), только для ключей MENU.

Запуск: ../../../../.venv/bin/python gear_tests.py [ключи]  ->  сборки в build/steps/ (без ключей — все), пункт меню для all, маски вещей из
отдельных пунктов — в build/masks/ (только отсюда: сборки из тестов пишут маску рядом со своим пакетом), при сборке
«all» ещё общий лист img/set1_all_build.jpg. Папки raiden-gear-* в build/menu/, которых нет в MENU, удаляются
"""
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
BACK_RIGHT = -3 * np.pi / 4


def item_id(key):
    return ID_PREFIX + key


def item_title(key):
    return TITLE_PREFIX + ITEMS[key][0]


def build_layers(layers, steps, base=gl.ORIG):
    """Слои по очереди от base; пакет слоя n — <steps>/<n>-<имя>/CHAR_Raiden_B.xxx. Возвращает последний пакет."""
    if os.path.isdir(steps):
        shutil.rmtree(steps)
    cur = base
    for n, (name, fn) in enumerate(layers, 1):
        cur = fn(os.path.join(steps, f'{n}-{name}', gl.CHAR), cur)
    return cur


def final_package(key, root=gl.BUILD):
    """Пакет последнего слоя пункта в <root>/steps/<ключ>/."""
    steps = os.path.join(root, 'steps', key)
    last = max(os.listdir(steps), key=lambda d: int(d.split('-', 1)[0]))
    return os.path.join(steps, last, gl.CHAR)


def build_steps(key, root=gl.BUILD, base=gl.ORIG):
    """Слои пункта в <root>/steps/<ключ>/ с проверкой меша. Возвращает последний пакет."""
    _, layers = ITEMS[key]
    built = build_layers(layers, os.path.join(root, 'steps', key), base)
    errs = gl.structure_errors(built)
    if errs:
        raise ValueError(f'{built}: меш испорчен, пункт не собран: ' + '; '.join(errs))
    return built


def build_item(key, root=gl.BUILD, base=gl.ORIG):
    """Пункт переключателя <root>/menu/raiden-gear-<ключ>/ из слоёв пункта. Возвращает папку пункта."""
    built = build_steps(key, root, base)
    out = os.path.join(root, 'menu', item_id(key))
    # старый пункт убирается только после удачной сборки: при ошибке в меню не останется полупустой папки
    if os.path.isdir(out):
        shutil.rmtree(out)
    gl.pack_item(out, item_id(key), item_title(key), built)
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
             ('шляпа сзади справа', dict(yaw=BACK_RIGHT, **HAT_CLOSE)),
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


if __name__ == '__main__':
    main(sys.argv[1:])
