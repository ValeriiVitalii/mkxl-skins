"""Каменные предплечья и кулаки «Набора 1»: тестовый пакет поверх нынешнего «Набора 1» (Друза + пояс).

build(out, base) двигает вершины кожи предплечий и кистей и рисует в Diff тень под кромками пластин и светлые
кромки, в Norm — канавку под кромкой; Pmsk не меняется. Краска — множитель на текстуру самой основы, поэтому на
расцветке остаются её цвета и прожилки. Размер файла не меняется, текстуры для просмотра кладутся рядом в textures/.

Запуск: ../../../../.venv/bin/python build_set1_arms.py — собирает OUT из BASE и рисует листы SHEET и BEND_SHEET.
"""
import os
import warnings

import numpy as np

from donor import ROOT       # первым: добавляет корень проекта в путь импорта
import set1_arms
from build_druza import top_level
from build_set1_belt import write_blocks
from mkx_package import Package
from slots import MeshEdit

warnings.filterwarnings('ignore', category=RuntimeWarning)    # ложные предупреждения matmul у numpy на Accelerate

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = set1_arms.BASE
OUT = os.path.join(HERE, 'build', 'set1-tests', 'arms', 'CHAR_Tremor_A.xxx')
SHEET = os.path.join(HERE, 'img', 'set1_arms_build.jpg')
BEND_SHEET = os.path.join(HERE, 'img', 'set1_arms_bend.jpg')
SKIN_BASE = os.path.join(HERE, 'build', 'druza-skins', 'tremor-blood-crystal-set1', 'belt', 'CHAR_Tremor_A.xxx')
TEXTURES = ('Diff', 'Norm', 'Pmsk')
POSE = 62                                                          # руки опущены, как в эскизе
SHOTS = [(1.5, (5, -30, 118), 11.5), (0.7, (5, -22, 122), 9.5)]    # ракурсы эскиза ideas_sketch: 'arms'


def build(out, base):
    pkg = Package.load(base)
    sources = [top_level(pkg, f'Tremor_A1_{n}') for n in TEXTURES]
    edit = MeshEdit.load(pkg)
    arms = set1_arms.apply(edit)
    edit.write()
    images = set1_arms.paint(edit, arms, *sources)
    tex_dir = os.path.join(os.path.dirname(out), 'textures')
    os.makedirs(tex_dir, exist_ok=True)
    for n, img in zip(TEXTURES, images):
        img.save(os.path.join(tex_dir, f'Tremor_A1_{n}.png'))
        blocks = write_blocks(pkg, f'Tremor_A1_{n}', img)
        print(f'Tremor_A1_{n}: перекодировано блоков BC7 {blocks}')
    pkg.save(out, target_size=os.path.getsize(base))
    lift = arms.lift[arms.moved]
    share = set1_arms.rock_share(edit, np.asarray(sources[0].convert('RGBA')), np.asarray(images[0].convert('RGBA')))
    print(f'предплечья и кисти: сдвинуто вершин {len(arms.moved)}, сдвиг {lift.min():.2f}–{lift.max():.2f} см')
    print(f'треугольников под краской: {len(arms.paint_rows[1])} на руку; каменный прямоугольник предплечья задет на {share:.1%}')
    print(f'сохранено {out}: {os.path.getsize(out)} байт, основа {os.path.getsize(base)} байт')
    return out


def render_sheet(base, built, path=SHEET, title='Набор 1: каменные предплечья и кулаки (из собранного пакета, руки опущены)'):
    from ideas_lib import Model, sheet
    a, b = Model(base).pose(POSE), Model(built).pose(POSE)
    cells = []
    for shot in SHOTS:
        cells += [(a.shot(*shot), 'Сейчас: «Набор 1»'), (b.shot(*shot), 'С каменными предплечьями')]
    return sheet(cells, 2, path, title)


# --- проверка сгибов: локоть и запястье -------------------------------------------------------------------------

def _axis_rot(u, a):
    u = np.asarray(u, 'f8') / np.linalg.norm(u)
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def bent(model, arm_down, elbow, wrist):
    """Копия модели ideas_lib.Model: руки опущены на arm_down градусов, локти согнуты ещё на elbow, кисти — на
    wrist (плюс — тыл кисти к предплечью). Линейное смешивание по костям, как pose_check_lib.posed, только
    с поворотами предплечья и кисти вокруг осей сгиба (ось локтя — поперёк плоскости плеча и предплечья,
    ось запястья — вдоль линии костяшек)."""
    from mkx_skelmesh import mesh_skeleton
    from pose_check_lib import _world
    from render import unpack_bones
    names, parents, q, t = mesh_skeleton(model.pkg, model.m)
    R0, T0 = _world(names, parents, q, t)
    b = model.bones
    extra = {}
    for side, n in ((-1, 'Left'), (1, 'Right')):
        shoulder, el, wr = b[n + 'Arm'], b[n + 'ForeArm'], b[n + 'Hand']
        across = b[f'{n}HandIndex1'] - b[f'{n}HandPinky1']
        down = _axis_rot([1, 0, 0], -side * np.radians(arm_down))
        flex = _axis_rot(down @ np.cross(el - shoulder, wr - el), np.radians(elbow))
        # _world добавляет поворот кости поверх поворота родителя, поэтому оси берутся уже повёрнутыми
        extra[n + 'Arm'] = down
        extra[n + 'ForeArm'] = flex
        extra[n + 'Hand'] = _axis_rot(flex @ down @ across, side * np.radians(wrist))
    R1, T1 = _world(names, parents, q, t, extra)
    P, N = model.P.astype('f8'), model.N.astype('f8')
    bi, bw = unpack_bones(model.s['skin'])
    PP, NN = np.zeros_like(P), np.zeros_like(N)
    for c in model.m.chunks:
        sl = slice(c.base_vertex, c.base_vertex + c.rigid + c.soft)
        bmap = np.array(c.bone_map)
        for k in range(4):
            bb = bmap[np.minimum(bi[sl, k], len(bmap) - 1)]
            M = np.einsum('nij,nkj->nik', R1[bb], R0[bb])
            PP[sl] += bw[sl, k, None] * (np.einsum('nij,nj->ni', M, P[sl] - T0[bb]) + T1[bb])
            NN[sl] += bw[sl, k, None] * np.einsum('nij,nj->ni', M, N[sl])
    out = model.copy()
    out.P, out.N = PP, NN / np.maximum(np.linalg.norm(NN, axis=1, keepdims=True), 1e-6)
    return out


def render_bend(base, built, path=BEND_SHEET):
    """Лист «до / после» с согнутыми локтями и запястьями: не выворачиваются ли пластины на сгибах."""
    from ideas_lib import Model, sheet
    a, b = Model(base), Model(built)
    poses = [((62, 95, 0), (1.2, (12, -40, 132), 9.0), 'локоть 95°'),
             ((62, 95, 40), (1.9, (16, -42, 132), 9.0), 'локоть 95°, тыл кисти к предплечью 40°'),
             ((62, 60, -45), (1.0, (14, -38, 126), 9.0), 'локоть 60°, кисть к ладони 45°')]
    cells = []
    for pose, shot, label in poses:
        cells += [(bent(a, *pose).shot(*shot), f'Сейчас: {label}'), (bent(b, *pose).shot(*shot), f'С пластинами: {label}')]
    return sheet(cells, 2, path, 'Набор 1: каменные предплечья на сгибах (из собранного пакета)')


if __name__ == '__main__':
    built = build(OUT, BASE)
    print(f'лист: {render_sheet(BASE, built)}')
    print(f'сгибы: {render_bend(BASE, built)}')
