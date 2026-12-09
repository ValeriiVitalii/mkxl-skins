"""Пробник маски: какие куски металла на кости Mask, сколько вершин, есть ли изнанка, с чем сварена,
делят ли её точки атласа чужие треугольники, где кости головы и кожа под маской.

Запуск: ../../../../.venv/bin/python mask_probe.py [пакет]
"""
import sys

import numpy as np

from donor import world_bones
from druza_mesh import ATLAS_SECTIONS, _rows, erode, raster
from ideas_lib import SET1
from mkx_package import Package
from mkx_skelmesh import mesh_skeleton
from render import unpack_bones
from slots import MeshEdit
from tremor_parts import components


def main(path=SET1):
    edit = MeshEdit.load(Package.load(path))
    m, s, names = edit.mesh, edit.streams, edit.names
    P = s['positions'].astype('f8')
    N = (s['tangents'][:, 4:7].astype('f8') - 127.5) / 127.5
    bmap = np.array(m.chunks[m.sections[0].chunk].bone_map)
    bi, bw = unpack_bones(s['skin'])
    print('кости секции 0:', [names[b] for b in bmap])
    nm, parents, q, t = mesh_skeleton(edit.pkg, m)
    bones = world_bones(nm, parents, q, t)[0]
    for b in ('Head', 'Mask', 'Neck', 'Neck1', 'Jaw', 'HeadEnd', 'Head_End'):
        if b in bones:
            print(f'кость {b}: {np.round(bones[b], 2)}')
    print('кости с Head/Mask/Jaw в имени:', [n for n in nm if any(k in n for k in ('Head', 'Mask', 'Jaw', 'Eye'))])

    parts = []
    for tt in components(m, s, 0):
        v = np.unique(tt)
        w = np.zeros(len(names))
        for k in range(4):
            np.add.at(w, bmap[bi[v, k]], bw[v, k])
        bone = names[int(w.argmax())]
        if bone == 'Mask':
            parts.append((tt, v, w))
    print(f'кусков с главной костью Mask: {len(parts)}')
    for tt, v, w in parts:
        top = [f'{names[i]}:{w[i] / len(v):.2f}' for i in np.argsort(-w)[:3] if w[i] > 0]
        print(f'  треуг {len(tt):5} вершин {len(v):5} bbox {P[v].min(0).round(1)} {P[v].max(0).round(1)} {top}')
    tris = np.concatenate([tt for tt, _, _ in parts])
    v = np.unique(tris)
    print(f'итого: треугольников {len(tris)}, вершин {len(v)}')
    # все ли вершины целиком на Mask
    vb = bmap[bi[v]]
    only = ((vb == names.index('Mask')) | (bw[v] == 0)).all(1)
    print(f'вершин целиком на Mask: {only.sum()} из {len(v)}; веса прочих: '
          f'{sorted({names[b] for b, ww in zip(vb[~only].ravel(), bw[v][~only].ravel()) if ww > 0})}')
    c = P[v].mean(0)
    print(f'центр маски {c.round(2)}, габариты {P[v].min(0).round(2)} — {P[v].max(0).round(2)}')

    # изнанка: нормаль смотрит к центру головы
    for name, ctr in (('(2,0,197)', np.array([2.0, 0.0, 197.0])), ('Head', bones.get('Head')), ('Mask', bones.get('Mask'))):
        if ctr is None:
            continue
        ray = P[v] - ctr
        ray /= np.linalg.norm(ray, axis=1, keepdims=True)
        dot = np.sum(ray * N[v], axis=1)
        print(f'центр {name}: нормаль наружу у {np.sum(dot > 0.1)}, внутрь у {np.sum(dot < -0.1)}, вбок {np.sum(np.abs(dot) <= 0.1)}'
              f'; ближайшая вершина маски {np.linalg.norm(P[v] - ctr, axis=1).min():.2f} см')

    # сварка: номера точек и совпадающие позиции с вершинами вне маски
    pm = s['point_map']
    outside = np.ones(len(P), bool)
    outside[v] = False
    shared_ids = set(pm[v].tolist()) & set(pm[outside].tolist())
    print(f'номеров точек маски, которые есть у вершин вне маски: {len(shared_ids)}')
    key = lambda p: tuple(np.round(p, 3).tolist())
    out_pos = {}
    for i in np.where(outside)[0]:
        out_pos.setdefault(key(P[i]), []).append(i)
    welded = [i for i in v if key(P[i]) in out_pos]
    print(f'вершин маски, совпадающих по позиции с вершинами вне маски: {len(welded)}')
    if welded:
        sec_of = np.full(len(P), -1)
        for si in range(len(m.sections)):
            sec_of[np.unique(edit.tris[_rows(edit, (si,))])] = si
        who = {}
        for i in welded:
            for j in out_pos[key(P[i])]:
                who[int(sec_of[j])] = who.get(int(sec_of[j]), 0) + 1
        print('   с какими секциями:', who)

    # ближайшие вершины других секций к маске
    for si in range(len(m.sections)):
        if si == 0:
            continue
        ov = np.unique(edit.tris[_rows(edit, (si,))])
        near = ov[np.linalg.norm(P[ov] - c, axis=1) < 15]
        if len(near):
            d = np.linalg.norm(P[v][:, None] - P[near][None], axis=-1).min(1)
            print(f'секция {si}: вершин в 15 см от центра маски {len(near)}, мин. расстояние от маски {d.min():.3f}, '
                  f'вершин маски ближе 0.3 см {np.sum(d < 0.3)}, ближе 1 см {np.sum(d < 1)}')

    # атлас
    rows0 = _rows(edit, (0,))
    key_t = {tuple(x) for x in tris.tolist()}
    mrows = np.array([r for r in rows0 if tuple(edit.tris[r].tolist()) in key_t])
    others = np.setdiff1d(_rows(edit, ATLAS_SECTIONS), mrows)
    mine = raster(edit.UV[edit.tris[mrows], :2], 2048)
    other = raster(edit.UV[edit.tris[others], :2], 2048)
    print(f'строк треугольников маски {len(mrows)}; точек атласа под маской {mine.sum()}, '
          f'из них под чужими {np.sum(mine & other)}, под чужими (сжатыми на 1) {np.sum(mine & erode(other, 1))}')
    uv = edit.UV[v, :2]
    print(f'uv маски: {uv.min(0).round(3)} — {uv.max(0).round(3)}')
    # самоналожение развёртки: две части маски в одних точках атласа (симметрия)
    tuv = edit.UV[edit.tris[mrows], :2]
    left = edit.P[edit.tris[mrows]].mean(1)[:, 1] < 0
    a, b = raster(tuv[left], 2048), raster(tuv[~left], 2048)
    print(f'левая половина {a.sum()} точек, правая {b.sum()}, общих {np.sum(a & b)}')


if __name__ == '__main__':
    main(*sys.argv[1:])
