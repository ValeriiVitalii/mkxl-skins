"""Поза «руки вниз» линейным смешиванием по костям — общая часть для проверок и эскизов."""
import numpy as np
from mkx_skelmesh import mesh_skeleton
from render import unpack_normals, unpack_bones


def _qmat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _world(names, parents, q, t, extra=None):
    R, T = [None] * len(names), [None] * len(names)
    for i in range(len(names)):
        r, tt = _qmat(q[i].astype('f8')), t[i].astype('f8')
        if i == 0:
            R[i], T[i] = r, tt
        else:
            R[i], T[i] = R[parents[i]] @ r, T[parents[i]] + R[parents[i]] @ tt
        if extra and names[i] in extra:
            R[i] = extra[names[i]] @ R[i]
    return np.array(R), np.array(T)


def posed(pkg, m, s, degrees, positions=None, normals=None):
    """Позиции и нормали всех вершин меша с руками, опущенными на degrees градусов."""
    names, parents, q, t = mesh_skeleton(pkg, m)
    a = np.radians(degrees)
    rx = lambda a: np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    R0, T0 = _world(names, parents, q, t)
    R1, T1 = _world(names, parents, q, t, {'LeftArm': rx(a), 'RightArm': rx(-a)})
    P = (s['positions'] if positions is None else positions).astype('f8')
    N = (unpack_normals(s['tangents']) if normals is None else normals).astype('f8')
    bi, bw = unpack_bones(s['skin'])
    PP, NN = np.zeros_like(P), np.zeros_like(N)
    for c in m.chunks:
        sl = slice(c.base_vertex, c.base_vertex + c.rigid + c.soft)
        bmap = np.array(c.bone_map)
        for k in range(4):
            b = bmap[np.minimum(bi[sl, k], len(bmap) - 1)]
            M = np.einsum('nij,nkj->nik', R1[b], R0[b])
            PP[sl] += bw[sl, k, None] * (np.einsum('nij,nj->ni', M, P[sl] - T0[b]) + T1[b])
            NN[sl] += bw[sl, k, None] * np.einsum('nij,nj->ni', M, N[sl])
    NN /= np.maximum(np.linalg.norm(NN, axis=1, keepdims=True), 1e-6)
    return PP.astype('f4'), NN.astype('f4')
