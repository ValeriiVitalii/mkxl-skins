"""Сборка «Друзы»: копия пакета Тремора с новой геометрией плеч и рук и перекрашенным атласом.

По умолчанию основа — оригинал из backup/, результат — build/druza/CHAR_Tremor_A.xxx того же размера;
текстуры для просмотра — рядом, в textures/. Основой может быть и пакет скина: тогда его материалы и
текстуры остаются, «Друза» рисуется поверх. Основа и папка игры не трогаются.
"""
import os

import numpy as np
from PIL import Image

from donor import ROOT       # первым: добавляет корень проекта в путь импорта
import mkx_texture
from druza_mesh import apply
from druza_paint import CRYSTAL_RGB, paint
from mkx_package import Package
from slots import MeshEdit, find_slot

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, 'backup', 'CHAR_Tremor_A.xxx')
OUT = os.path.join(HERE, 'build', 'druza', 'CHAR_Tremor_A.xxx')
TEXTURES = ('Diff', 'Norm', 'Pmsk')


def box_mips(img, sizes):
    """Уровни текстуры усреднением 2×2 по каждому каналу отдельно.

    Так построены уровни в оригинале. Pillow при уменьшении RGBA умножает цвет на альфу, и у маски Pmsk,
    где альфа — это слой материала, а не прозрачность, мелкие уровни выходили почти чёрными.
    """
    a = np.asarray(img.convert('RGBA'), 'f8')
    out = []
    for w, h in sizes:
        while a.shape[1] > w or a.shape[0] > h:
            a = a.reshape(a.shape[0] // 2, 2, a.shape[1] // 2, 2, 4).mean((1, 3))
        if a.shape[:2] != (h, w):
            raise ValueError(f'уровень {w}×{h} не получается делением пополам из {img.size}')
        out.append(Image.fromarray(np.clip(np.round(a), 0, 255).astype('u1'), 'RGBA'))
    return out


def write_texture(pkg, name, img):
    """Как mkx_texture.replace_texture, но уровни строятся box_mips."""
    tex = mkx_texture.read_texture(pkg, name)
    if tex.format != mkx_texture.PF_BC7:
        raise ValueError(f'{name}: формат {tex.format}, а не BC7')
    for mip, level in zip(tex.mips, box_mips(img, [(m.width, m.height) for m in tex.mips])):
        data = mkx_texture.encode_bc7(level)
        if len(data) != mip.size:
            raise ValueError(f'{name}: уровень {mip.width} занял {len(data)} байт, а место под него {mip.size}')
        pkg.data[mip.offset:mip.offset + mip.size] = data


def top_level(pkg, name):
    tex = mkx_texture.read_texture(pkg, name)
    return mkx_texture.decode_mip(pkg, tex.mips[0])


def main(out=OUT, base=SRC, crystal_rgb=CRYSTAL_RGB):
    pkg = Package.load(base)
    sources = [top_level(pkg, f'Tremor_A1_{n}') for n in TEXTURES]
    edit = MeshEdit.load(pkg)
    layout = apply(edit)
    edit.write()
    images = paint(edit, layout, *sources, crystal_rgb=crystal_rgb)
    tex_dir = os.path.join(os.path.dirname(out), 'textures')
    os.makedirs(tex_dir, exist_ok=True)
    for n, img in zip(TEXTURES, images):
        img.save(os.path.join(tex_dir, f'Tremor_A1_{n}.png'))
        write_texture(pkg, f'Tremor_A1_{n}', img)
    pkg.save(out, target_size=os.path.getsize(base))
    for side, name in ((-1, 'левое'), (1, 'правое')):
        slot = find_slot(edit, side)
        used = int((np.ptp(edit.tris[slot.tri_rows], axis=1) > 0).sum())
        print(f'{name} плечо: занято треугольников {used} из {len(slot.tri_rows)}, вершин слота {len(slot.verts)}')
    print(f'чешуя: сдвинуто вершин {int((layout.height > 0.05).sum())}')
    print(f'сохранено {out}: {os.path.getsize(out)} байт, основа {os.path.getsize(base)} байт')
    return out


if __name__ == '__main__':
    main()
