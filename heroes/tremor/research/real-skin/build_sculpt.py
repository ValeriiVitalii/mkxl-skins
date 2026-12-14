"""Опыт 1: «лепка». Существующие плечевые пластины Тремора растягиваются в наплечники, накрывающие дельту.

Меняются только координаты и нормали уже существующих вершин: число вершин, треугольников и размер пакета те же.
Результат пишется в build/sculpt/ (копия; оригинал в backup/ не трогается).
"""
import os, sys, numpy as np
from donor import ROOT
from mkx_package import Package
from mkx_skelmesh import read_mesh, read_streams, mesh_skeleton
from render import unpack_bones
from tremor_parts import components

SX, SY, SZ, DROOP = 1.45, 2.15, 1.25, 0.42   # растяжение по осям и «свес» вниз по мере удаления от шеи


def sculpt(pkg):
    m = read_mesh(pkg, 'Tremor_A'); s = read_streams(pkg, m)
    names = mesh_skeleton(pkg, m)[0]
    P, T = s['positions'].copy(), s['tangents'].copy()
    bi, bw = unpack_bones(s['skin'])
    bmap = np.array(m.chunks[0].bone_map)
    moved = 0
    for tt in components(m, s, 0):
        v = np.unique(tt)
        w = np.zeros(len(names))
        for k in range(4): np.add.at(w, bmap[bi[v, k]], bw[v, k])
        w /= len(v)
        side = np.sign(P[v, 1].mean())
        sh = w[names.index('LeftShoulder' if side < 0 else 'RightShoulder')]
        c = P[v].mean(0)
        if sh < 0.6 or c[2] < 178 or not 14 < abs(c[1]) < 36:
            continue
        pivot = np.array([-3.5, side * 15.0, 176.0], 'f4')
        A = np.array([[SX, 0, 0], [0, SY, 0], [0, -DROOP * side * SY, SZ]], 'f4')
        P[v] = pivot + (P[v] - pivot) @ A.T
        inv_t = np.linalg.inv(A).T
        for at, mat in ((0, A), (4, inv_t)):   # касательная преобразуется матрицей, нормаль — обратной транспонированной
            vec = (T[v, at:at + 3].astype('f4') - 127.5) / 127.5 @ mat.T
            vec /= np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-6)
            T[v, at:at + 3] = np.clip(np.round(vec * 127.5 + 127.5), 0, 255).astype('u1')
        moved += len(v)
    pkg.data[s['positions_at']:s['positions_at'] + P.nbytes] = P.astype('<f4').tobytes()
    pkg.data[s['tangents_at']:s['tangents_at'] + T.nbytes] = T.tobytes()
    return moved


if __name__ == '__main__':
    src = os.path.join(ROOT, 'backup', 'CHAR_Tremor_A.xxx')
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'build', 'sculpt', 'CHAR_Tremor_A.xxx')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    pkg = Package.load(src)
    print('moved vertices', sculpt(pkg))
    pkg.save(out, target_size=os.path.getsize(src))
    print('saved', out, os.path.getsize(out), '== original', os.path.getsize(src))
