"""Пробник для вещи arms: кожа предплечий и кистей по костям, плотность сетки, общие точки атласа у двух рук,
пересечение с лепкой «Друзы», материалы вариаций кожи.

Запуск: ../../../../.venv/bin/python arms_probe.py
"""
import os
import warnings

import numpy as np

from donor import ROOT, world_bones   # первым: добавляет корень проекта в путь импорта
import mkx_material
from druza_mesh import _rows, raster
from mkx_package import Package
from mkx_skelmesh import mesh_skeleton
from render import unpack_bones
from slots import MeshEdit

warnings.filterwarnings("ignore", category=RuntimeWarning)   # ложные предупреждения matmul у numpy на Accelerate
HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, 'build', 'druza-skins', 'tremor-set1', 'belt', 'CHAR_Tremor_A.xxx')
ORIG = os.path.join(ROOT, 'backup', 'CHAR_Tremor_A.xxx')


def main():
    pkg, orig = Package.load(BASE), Package.load(ORIG)
    e, e0 = MeshEdit.load(pkg), MeshEdit.load(orig)
    names, parents, q, t = mesh_skeleton(pkg, e.mesh)
    bones = world_bones(names, parents, q, t)[0]
    arm_bones = [n for n in names if any(k in n for k in ('ForeArm', 'Hand', 'Elbow', 'Wrist'))]
    print('кости рук:', len(arm_bones))
    for n in arm_bones:
        if n.startswith('Right'):
            print(f'  {n:28s} {np.round(bones[n], 1)}')
    for side in ('Left', 'Right'):
        el, ha = bones[side + 'ForeArm'], bones[side + 'Hand']
        kn = np.mean([bones[f'{side}Hand{f}1'] for f in ('Index', 'Middle', 'Ring', 'Pinky')], 0)
        print(f'{side}: предплечье {np.linalg.norm(ha - el):.1f} см, кисть до костяшек {np.linalg.norm(kn - ha):.1f} см')

    bi, bw = unpack_bones(e.SK)
    skin_rows = _rows(e, (2, 3))
    skin = np.unique(e.tris[skin_rows])
    w = {}
    for sec in (2, 3):
        rows = _rows(e, (sec,))
        v = np.unique(e.tris[rows])
        bmap = np.array(e.mesh.chunks[e.mesh.sections[sec].chunk].bone_map)
        for k in range(4):
            for vv, b, ww in zip(v, bmap[bi[v, k]], bw[v, k]):
                if ww > 0:
                    w.setdefault(int(vv), {}).setdefault(names[b], 0.0)
                    w[int(vv)][names[b]] += float(ww)
    fore_hand = lambda d: sum(x for n, x in d.items() if 'ForeArm' in n or ('Hand' in n and 'Hand' == n[-4:]) or n.endswith('Hand'))
    cnt = {}
    for vv in skin:
        d = w[int(vv)]
        top = max(d, key=d.get)
        if any(k in top for k in ('ForeArm', 'Hand')):
            cnt[top] = cnt.get(top, 0) + 1
    print('вершины кожи по главной кости (предплечья, кисти):')
    for n, c in sorted(cnt.items()):
        print(f'  {n:28s} {c}')

    # кожа, где вес предплечья + кисти (без пальцев) > 0.5
    P0 = e0.P.astype('f8')
    for side, name in ((-1, 'Left'), (1, 'Right')):
        sel = np.array([vv for vv in skin if sum(x for n, x in w[int(vv)].items() if n.startswith(name) and
                                                  ('ForeArm' in n or n == name + 'Hand')) > 0.5])
        el, ha = bones[name + 'ForeArm'], bones[name + 'Hand']
        ax = (ha - el) / np.linalg.norm(ha - el)
        tt = (P0[sel] - el) @ ax
        print(f'{name}: вершин с весом предплечья/кисти > 0.5: {len(sel)}, вдоль оси от локтя {tt.min():.1f}..{tt.max():.1f} см,'
              f' |y| {np.abs(P0[sel, 1]).min():.1f}..{np.abs(P0[sel, 1]).max():.1f}')
        # плотность: число разных позиций в кольце 2 см у середины предплечья и шаг колец
        uniq = np.unique(np.round(P0[sel], 3), axis=0)
        tu = (uniq - el) @ ax
        L = np.linalg.norm(ha - el)
        mid = uniq[np.abs(tu - L / 2) < 1.0]
        print(f'   разных точек в полосе 2 см на середине: {len(mid)}; гистограмма t (см): {np.histogram(tu, bins=np.arange(-6, L + 14, 2))[0].tolist()}')

    # сдвинутые «Друзой» и поясом вершины относительно оригинала
    moved = np.where(np.abs(e.P - e0.P).max(1) > 1e-4)[0]
    moved_skin = np.intersect1d(moved, skin)
    print(f'сдвинуто относительно оригинала: {len(moved)} вершин, из них кожи {len(moved_skin)};'
          f' |y| кожи {np.abs(P0[moved_skin, 1]).min():.1f}..{np.abs(P0[moved_skin, 1]).max():.1f}')
    for side, name in ((-1, 'Left'), (1, 'Right')):
        el = bones[name + 'ForeArm']
        ha = bones[name + 'Hand']
        ax = (ha - el) / np.linalg.norm(ha - el)
        ms = moved_skin[np.sign(P0[moved_skin, 1]) == side]
        print(f'   {name}: самая дальняя по оси предплечья сдвинутая «Друзой» вершина: {((P0[ms] - el) @ ax).max():.2f} см от локтя')

    # общие точки атласа у двух рук
    lo = 52
    c = P0[e.tris[skin_rows]].mean(1)
    rr = {side: skin_rows[c[:, 1] * side > lo] for side in (-1, 1)}
    uv = e.UV[:, :2].astype('f8')
    L_, R_ = raster(uv[e.tris[rr[-1]]], 2048), raster(uv[e.tris[rr[1]]], 2048)
    print(f'атлас кожи рук |y|>{lo}: левая {L_.sum()} точек, правая {R_.sum()}, общих {(L_ & R_).sum()}')
    vl, vr = uv[np.unique(e.tris[rr[-1]])], uv[np.unique(e.tris[rr[1]])]
    print(f'   v левой {vl[:, 1].min():.3f}..{vl[:, 1].max():.3f}, правой {vr[:, 1].min():.3f}..{vr[:, 1].max():.3f}')
    others = np.setdiff1d(_rows(e, (0, 1, 2, 3, 6, 7)), np.concatenate([rr[-1], rr[1]]))
    O = raster(uv[e.tris[others]], 2048)
    print(f'   точек рук, которые делят чужие треугольники (кромка у локтя): {((L_ | R_) & O).sum()}')
    # зеркальны ли руки по положению: каждой вершине правой руки — вершина левой в (x, -y, z)
    vr_, vl_ = np.unique(e.tris[rr[1]]), np.unique(e.tris[rr[-1]])
    keyl = {tuple(p) for p in np.round(P0[vl_] * [1, -1, 1], 2).tolist()}
    print(f'   правых вершин с зеркальной парой слева: {np.mean([tuple(p) in keyl for p in np.round(P0[vr_], 2).tolist()]):.3f}')

    # сварка кожи рук с другими секциями
    others_v = np.setdiff1d(np.unique(e.tris[_rows(e, [i for i in range(9) if i not in (2, 3)])]), skin)
    welded = {tuple(p) for p in np.round(P0[others_v], 3).tolist()}
    arm = skin[np.abs(P0[skin, 1]) > 52]
    wv = [vv for vv in arm if tuple(np.round(P0[vv], 3).tolist()) in welded]
    print(f'кожа рук |y|>52, сваренная с другими секциями: {len(wv)}', np.round(P0[wv][:10], 1).tolist())
    # секции 2 и 3 на руках
    for sec in (2, 3):
        v = np.unique(e.tris[_rows(e, (sec,))])
        print(f'секция {sec}: вершин рук |y|>52: {(np.abs(P0[v, 1]) > 52).sum()}')

    # материалы вариаций кожи
    for mic in sorted({x.name for x in pkg.exports if x.name.startswith('TR_A1_Skin')}):
        try:
            tex = mkx_material._param_slots(pkg, mic, 'TextureParameterValues')
            refs = {}
            for k, pos in tex.items():
                r = int(np.frombuffer(pkg.data, '<i4', 1, pos)[0])
                refs[k] = pkg.exports[r - 1].name if r > 0 else r
            print(mic, refs)
        except Exception as ex:
            print(mic, 'текстур нет:', ex)


if __name__ == '__main__':
    main()
