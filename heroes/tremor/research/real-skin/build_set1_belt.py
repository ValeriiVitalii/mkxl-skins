"""Пояс и наколенники «Набора 1»: шаг сборки поверх пакета, в котором уже есть «Друза».

build(out, base) двигает вершины штанов на коленях и перекрашивает пластину пояса и наколенники в камень с
предплечья основы — поэтому на расцветке камень выходит с её прожилками. Размер файла не меняется, текстуры
для просмотра кладутся рядом в textures/. Вызывается из druza_skins.build_variant для каждого пункта набора;
сам по себе запускается только ради листа «до и после» (img/set1_belt_build.jpg) на «По умолчанию».

Запуск: ../../../../.venv/bin/python build_set1_belt.py
"""
import os
import struct

import numpy as np
from PIL import Image

from donor import ROOT       # первым: добавляет корень проекта в путь импорта
import build_druza
import mkx_texture
import set1_belt
from build_druza import box_mips, top_level
from mkx_package import Package
from slots import MeshEdit

HERE = os.path.dirname(os.path.abspath(__file__))
# «Друза» без пояса на оригинальных цветах; druza_skins.build_variant кладёт такую же основу каждого пункта в <id>/druza/
BASE = os.path.join(HERE, 'build', 'druza-skins', 'tremor-set1', 'druza', 'CHAR_Tremor_A.xxx')
SHEET = os.path.join(HERE, 'img', 'set1_belt_build.jpg')
TEXTURES = ('Diff', 'Norm', 'Pmsk')
SHOTS = [(0.25, (0, 0, 84), 7.6), (0.95, (0, 0, 84), 7.6)]      # ракурсы эскиза ideas_sketch: 'belt'


def ensure_base(path=BASE):
    try:
        Package.load(path)
    except (OSError, ValueError, struct.error, IndexError):
        build_druza.main(path)
    return path


def _pool(mask, f):
    """Есть ли True в каждом квадрате f×f (края дополняются до кратного f)."""
    h, w = mask.shape
    H, W = -(-h // f) * f, -(-w // f) * f
    m = np.zeros((H, W), bool)
    m[:h, :w] = mask
    return m.reshape(H // f, f, W // f, f).any((1, 3))


def write_blocks(pkg, name, img):
    """Как build_druza.write_texture (уровни — тем же box_mips), но перекодирует только блоки BC7 4×4, в которые
    попала краска. Перекодирование всей текстуры уже сжатой в BC7 меняет около 5% блоков, где краски нет
    (до 74 из 255 на точку), поэтому остальные блоки остаются байт в байт как в основе."""
    tex = mkx_texture.read_texture(pkg, name)
    if tex.format != mkx_texture.PF_BC7:
        raise ValueError(f'{name}: формат {tex.format}, а не BC7')
    new = np.asarray(img.convert('RGBA'))
    changed = (new != np.asarray(mkx_texture.decode_mip(pkg, tex.mips[0]).convert('RGBA'))).any(-1)
    if not changed.any():
        return 0
    levels = box_mips(img, [(m.width, m.height) for m in tex.mips])
    total = 0
    for mip, level in zip(tex.mips, levels):
        hit = _pool(changed, tex.mips[0].width // mip.width)
        cur = np.asarray(mkx_texture.decode_mip(pkg, mip).convert('RGBA')).copy()
        cur[hit] = np.asarray(level)[hit]
        data = np.frombuffer(mkx_texture.encode_bc7(Image.fromarray(cur)), 'u1')
        if len(data) != mip.size:
            raise ValueError(f'{name}: уровень {mip.width} занял {len(data)} байт, а место под него {mip.size}')
        blocks = _pool(hit, 4).ravel()
        dst = np.frombuffer(pkg.data, 'u1', mip.size, mip.offset).reshape(-1, 16)
        dst[blocks] = data.reshape(-1, 16)[blocks]
        total += int(blocks.sum())
    return total


def render_sheet(base, built, path=SHEET, title='Набор 1: пояс и наколенники (из собранного пакета)'):
    from ideas_lib import Model, sheet
    a, b = Model(base), Model(built)
    cells = []
    for shot in SHOTS:
        cells += [(a.shot(*shot), 'Только «Друза»'), (b.shot(*shot), 'С поясом и наколенниками')]
    return sheet(cells, 2, path, title)


def build(out, base):
    pkg = Package.load(base)
    sources = [top_level(pkg, f'Tremor_A1_{n}') for n in TEXTURES]
    edit = MeshEdit.load(pkg)
    belt = set1_belt.apply(edit)
    edit.write()
    images = set1_belt.paint(edit, belt, *sources)
    tex_dir = os.path.join(os.path.dirname(out), 'textures')
    os.makedirs(tex_dir, exist_ok=True)
    for n, img in zip(TEXTURES, images):
        img.save(os.path.join(tex_dir, f'Tremor_A1_{n}.png'))
        blocks = write_blocks(pkg, f'Tremor_A1_{n}', img)
        print(f'Tremor_A1_{n}: перекодировано блоков BC7 {blocks}')
    pkg.save(out, target_size=os.path.getsize(base))
    lift = belt.lift[belt.moved]
    print(f'наколенники: сдвинуто вершин {len(belt.moved)}, сдвиг {lift.min():.2f}–{lift.max():.2f} см')
    print(f'пластина пояса: треугольников {len(belt.plate_rows)}')
    print(f'сохранено {out}: {os.path.getsize(out)} байт, основа {os.path.getsize(base)} байт')
    return out


if __name__ == '__main__':
    built = build(os.path.join(os.path.dirname(os.path.dirname(BASE)), 'CHAR_Tremor_A.xxx'), ensure_base())
    print(f'лист: {render_sheet(BASE, built)}')
