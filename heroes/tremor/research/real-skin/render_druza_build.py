"""Лист с видами модели из собранного пакета: render_druza_build.py <пакет> [картинка].

Меш и атлас Tremor_A1_Diff читаются из самого пакета, кристаллы рисуются своей развёрткой, без подкраски.
Вершины, привязанные к ключице, в позах не двигаются — как в игре.
"""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from donor import ROOT, load    # первым: добавляет корень проекта в путь импорта
import mkx_texture
from pose_check_lib import posed
from render import Canvas, unpack_normals

HIDDEN = ('TR_A_EyeFilm_MIC', 'TR_A_EyeLashes_MIC')
CELL = (900, 700)
SHOTS = [('t', 0.0, (0, 0, 172), 7.2, 'Спереди'), ('t', 0.75, (0, 0, 172), 7.2, 'Три четверти'),
         ('t', np.pi - 0.6, (0, 0, 172), 7.2, 'Сзади'), ('up', 0.0, (0, 0, 180), 6.4, 'Руки подняты на 60°, спереди'),
         ('down', 0.0, (0, 0, 166), 7.2, 'Руки вниз, спереди'), ('down', 0.75, (0, 0, 166), 7.2, 'Руки вниз, три четверти'),
         ('down', 1.5, (0, -30, 156), 12.0, 'Руки вниз, рука сбоку'), ('up', 0.75, (0, 0, 180), 6.4, 'Руки подняты, три четверти')]


def main(pkg_path, out_path):
    sheet = Image.new('RGB', (CELL[0] * 4, CELL[1] * 2), (24, 26, 32))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', 26)
    for k, (img, label) in enumerate(_cells(pkg_path, SHOTS)):
        x, y = (k % 4) * CELL[0], (k // 4) * CELL[1]
        sheet.paste(img, (x, y))
        draw.text((x + 14, y + 10), label, font=font, fill=(235, 235, 235))
    sheet.resize((2400, 933)).save(out_path)
    print('сохранено', out_path)


def _cells(pkg_path, shots):
    p, m, s, mats = load(pkg_path, 'Tremor_A')
    t = mkx_texture.read_texture(p, 'Tremor_A1_Diff')
    diff = mkx_texture.decode_mip(p, t.mips[0]).convert('RGB')
    eyes = Image.open(os.path.join(ROOT, 'out', 'Tremor_A_EyesMouth_Diff.png'))
    P, N, UV = s['positions'], unpack_normals(s['tangents']), s['uv'][:s['count'], :2]
    idx = np.array(m.indices)
    angles = {'down': 62, 'up': -60}
    poses = {k: (P, N) if k == 't' else posed(p, m, s, angles[k]) for k in {shot[0] for shot in shots}}
    cells = []
    for pose, yaw, center, scale, label in shots:
        bp, bn = poses[pose]
        c = Canvas(CELL[0], CELL[1], center, scale, yaw=yaw)
        for sec in m.sections:
            if mats[sec.material] in HIDDEN:
                continue
            tex = eyes if 'Eyes' in mats[sec.material] else diff
            c.draw(bp, bn, idx[sec.base_index:sec.base_index + sec.triangles * 3], UV, tex,
                   spec=0.25 if 'Metal' in mats[sec.material] else 0)
        cells.append((c.image(), label))
    return cells


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else 'img/druza_build_sheet.png')
