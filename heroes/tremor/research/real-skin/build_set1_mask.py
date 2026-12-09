"""Каменная маска «Набора 1»: тестовый пакет поверх нынешнего «Набора 1 — По умолчанию».

build(out, base) двигает вершины маски (шероховатость и два скола) и перекрашивает её в камень с предплечья
основы — на расцветке камень выходит с её прожилками. Размер файла не меняется, текстуры для просмотра
кладутся рядом в textures/. Основа только читается; druza_skins не импортируется (он потом будет вызывать
вещи сам).

Запуск: ../../../../.venv/bin/python build_set1_mask.py — собирает OUT из BASE и рисует лист SHEET.
"""
import os

from donor import ROOT       # первым: добавляет корень проекта в путь импорта
import set1_mask
from build_druza import top_level
from build_set1_belt import write_blocks
from mkx_package import Package
from slots import MeshEdit

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, 'build', 'druza-skins', 'tremor-set1', 'belt', 'CHAR_Tremor_A.xxx')     # только читать
OUT = os.path.join(HERE, 'build', 'set1-tests', 'mask', 'CHAR_Tremor_A.xxx')
SHEET = os.path.join(HERE, 'img', 'set1_mask_build.jpg')
TEXTURES = ('Diff', 'Norm', 'Pmsk')
SHOTS = [(0.0, (0, 0, 199), 26), (0.75, (0, 0, 199), 26)]      # ракурсы эскиза ideas_sketch: 'mask'


def build(out, base=BASE):
    if os.path.abspath(out) == os.path.abspath(base):
        raise ValueError('основа только читается: собирайте в другой файл')
    pkg = Package.load(base)
    sources = [top_level(pkg, f'Tremor_A1_{n}') for n in TEXTURES]
    edit = MeshEdit.load(pkg)
    mask = set1_mask.apply(edit)
    edit.write()
    images = set1_mask.paint(edit, mask, *sources)
    tex_dir = os.path.join(os.path.dirname(out), 'textures')
    os.makedirs(tex_dir, exist_ok=True)
    for n, img in zip(TEXTURES, images):
        img.save(os.path.join(tex_dir, f'Tremor_A1_{n}.png'))
        blocks = write_blocks(pkg, f'Tremor_A1_{n}', img)
        print(f'Tremor_A1_{n}: перекодировано блоков BC7 {blocks}')
    pkg.save(out, target_size=os.path.getsize(base))
    b = mask.bump[mask.bump != 0]
    print(f'маска: вершин {len(mask.verts)}, сдвинуто {len(mask.moved)}, сдвиг от {b.min():.2f} до {b.max():.2f} см')
    print(f'сохранено {out}: {os.path.getsize(out)} байт, основа {os.path.getsize(base)} байт')
    return out


def render_sheet(base, built, path=SHEET, title='Набор 1: каменная маска (из собранного пакета)'):
    from ideas_lib import Model, sheet
    a, b = Model(base), Model(built)
    cells = []
    for shot in SHOTS:
        cells += [(a.shot(*shot), 'Сейчас («Набор 1»)'), (b.shot(*shot), 'С каменной маской')]
    return sheet(cells, 2, path, title)


if __name__ == '__main__':
    built = build(OUT, BASE)
    print(f'лист: {render_sheet(BASE, built)}')
