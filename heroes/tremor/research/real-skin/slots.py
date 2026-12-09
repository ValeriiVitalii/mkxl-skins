"""Запись произвольной геометрии в «слоты» меша Tremor_A — на место родных плечевых пластин и заклёпок.

Число вершин, индексов и размеры буферов не меняются: новые вершины занимают вершины слота, лишние
схлопываются в одну точку, лишние треугольники становятся вырожденными.
"""
from dataclasses import dataclass

import numpy as np

from build_transplant import pack_skin
from mkx_skelmesh import mesh_skeleton, read_mesh, read_streams
from render import unpack_bones
from tremor_parts import components


class MeshEdit:
    """Изменяемые копии буферов меша Tremor_A; mesh и streams — исходное состояние на момент загрузки."""

    def __init__(self, pkg, mesh, streams, names):
        self.pkg, self.mesh, self.streams, self.names = pkg, mesh, streams, names
        n = streams['count']
        self.P = streams['positions'].astype('f4').copy()
        self.T = streams['tangents'].copy()
        self.SK = streams['skin'].copy()
        self.UV = streams['uv'][:n].astype('f4').copy()
        self.PM = streams['point_map'].astype('u2').copy()
        self.tris = np.array(mesh.indices, dtype='u2').reshape(-1, 3)
        self.adj = np.frombuffer(pkg.data, '<u2', streams['adjacency_count'], streams['adjacency_at']).reshape(-1, 12).copy()

    @classmethod
    def load(cls, pkg):
        m = read_mesh(pkg, 'Tremor_A')
        s = read_streams(pkg, m)
        return cls(pkg, m, s, mesh_skeleton(pkg, m)[0])

    def write(self):
        d, s = self.pkg.data, self.streams

        def put(at, arr):
            b = arr.tobytes()
            d[at:at + len(b)] = b

        put(s['positions_at'], self.P.astype('<f4'))
        put(s['tangents_at'], self.T.astype('u1'))
        put(s['skin_at'], self.SK.astype('u1'))
        uv = self.UV.astype('<f2')
        put(s['uv_at'], uv)
        put(s['uv_at'] + uv.nbytes, uv)          # в буфере развёрток блок записан дважды
        put(s['point_map_at'], self.PM.astype('<u2'))
        put(self.mesh.index_at, self.tris.astype('<u2'))
        put(s['adjacency_at'], self.adj.astype('<u2'))


@dataclass
class Slot:
    side: int
    verts: np.ndarray
    tri_rows: np.ndarray
    point_ids: list
    uv1_lo: np.ndarray
    uv1_hi: np.ndarray


def find_slot(edit, side):
    """Родные пластина и заклёпки плеча side (-1 левое, +1 правое) в исходном меше."""
    m, s, names = edit.mesh, edit.streams, edit.names
    bone = 'LeftShoulder' if side < 0 else 'RightShoulder'
    bmap = np.array(m.chunks[0].bone_map)
    bi, bw = unpack_bones(s['skin'])
    P = s['positions']
    parts = []
    for tt in components(m, s, 0):
        v = np.unique(tt)
        w = np.zeros(len(names))
        for k in range(4):
            np.add.at(w, bmap[bi[v, k]], bw[v, k])
        c = P[v].mean(0)
        if w[names.index(bone)] / len(v) >= 0.6 and c[2] > 178 and 14 < side * c[1] < 36:
            parts.append(tt)
    tris = np.concatenate(parts)
    key = {tuple(t) for t in tris.tolist()}
    sec = m.sections[0]
    rows0 = np.arange(sec.base_index // 3, sec.base_index // 3 + sec.triangles)
    orig = np.array(m.indices).reshape(-1, 3)
    tri_rows = np.array([r for r in rows0 if tuple(orig[r].tolist()) in key])
    ch = m.chunks[0]
    verts = np.array(sorted(np.unique(tris).tolist(), key=lambda i: (i < ch.base_vertex + ch.rigid, i)))
    # вторая развёртка заклёпок разбросана по всему атласу, поэтому диапазон берётся по самой пластине
    plate = np.unique(max(parts, key=len))
    uv1 = s['uv'][:s['count']][plate, 2:4].astype('f8')
    # номера точек, которые есть и у вершин вне слота (капюшон, ремни), новым вершинам не отдаются
    outside = np.ones(s['count'], bool)
    outside[verts] = False
    ids = set(s['point_map'][verts].tolist()) - set(s['point_map'][outside].tolist())
    return Slot(side, verts, tri_rows, sorted(ids),
                np.percentile(uv1, 2, axis=0), np.percentile(uv1, 98, axis=0))


def _unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


def _pack(vec):
    return np.clip(np.round(vec * 127.5 + 127.5), 0, 255).astype('u1')


def tangent_frames(P, UV0, tris, N):
    """Касательная (вдоль u) и нормаль в формате игры; байт 7 — знак бинормали: 255, если (N×T)·dP/dv > 0."""
    P, UV0, N = P.astype('f8'), UV0.astype('f8'), _unit(N.astype('f8'))
    tris = np.asarray(tris, 'i8')
    e1, e2 = P[tris[:, 1]] - P[tris[:, 0]], P[tris[:, 2]] - P[tris[:, 0]]
    d1, d2 = UV0[tris[:, 1]] - UV0[tris[:, 0]], UV0[tris[:, 2]] - UV0[tris[:, 0]]
    r = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    r = np.where(np.abs(r) > 1e-12, r, np.inf)
    dpdu = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) / r[:, None]
    dpdv = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) / r[:, None]
    area = np.linalg.norm(np.cross(e1, e2), axis=1)[:, None]
    su, sv = np.zeros_like(P), np.zeros_like(P)
    for k in range(3):
        np.add.at(su, tris[:, k], _unit(dpdu) * area)
        np.add.at(sv, tris[:, k], _unit(dpdv) * area)
    t = su - N * np.sum(su * N, axis=1, keepdims=True)
    # где развёртка вырождена, касательная — любая перпендикулярная нормали
    alt = np.cross(N, np.where(np.abs(N[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]]))
    t = np.where(np.linalg.norm(t, axis=1, keepdims=True) > 1e-9, t, alt)
    t = _unit(t)
    out = np.zeros((len(P), 8), 'u1')
    out[:, 0:3] = _pack(t)
    out[:, 4:7] = _pack(N)
    out[:, 7] = np.where(np.sum(np.cross(N, t) * sv, axis=1) > 0, 255, 0)
    return out


def fill_slot(edit, slot, pos, nrm, tris, uv0, uv1, bone):
    """Пишет геометрию в слот. tris — с обходом «наружу» (векторное произведение рёбер смотрит по нормали);
    в буфер они ложатся с обратным обходом, как у игры. Все вершины целиком привязаны к кости bone."""
    pos, tris = np.asarray(pos, 'f4'), np.asarray(tris, 'i8')
    k, q = len(pos), len(tris)
    if k > len(slot.verts) or q > len(slot.tri_rows):
        raise ValueError(f'не влезает в слот: {k}/{len(slot.verts)} вершин, {q}/{len(slot.tri_rows)} треугольников')
    groups = np.unique(np.round(pos.astype('f8'), 4), axis=0, return_inverse=True)[1].ravel()
    if groups.max() + 1 > len(slot.point_ids):
        raise ValueError(f'не хватает номеров точек: {groups.max() + 1}/{len(slot.point_ids)}')
    target, spare = slot.verts[:k], slot.verts[k:]
    ch = edit.mesh.chunks[0]
    b = list(ch.bone_map).index(edit.names.index(bone))
    edit.P[target] = pos
    edit.T[target] = tangent_frames(pos, uv0, tris, nrm)
    edit.SK[target] = pack_skin(np.array([[b, 0, 0, 0]] * k), np.array([[255, 0, 0, 0]] * k))
    edit.UV[target, 0:2] = uv0
    edit.UV[target, 2:4] = uv1
    edit.PM[target] = np.array(slot.point_ids)[groups]
    anchor = int(target[0])
    rest = slot.point_ids[groups.max() + 1:]
    for j, v in enumerate(spare.tolist()):
        edit.P[v], edit.T[v], edit.SK[v], edit.UV[v] = edit.P[anchor], edit.T[anchor], edit.SK[anchor], edit.UV[anchor]
        edit.PM[v] = rest[j] if j < len(rest) else edit.PM[anchor]
    game = target[tris[:, [0, 2, 1]]]
    rows = np.concatenate([game, np.full((len(slot.tri_rows) - q, 3), anchor)]).astype('u2')
    edit.tris[slot.tri_rows] = rows
    edit.adj[slot.tri_rows] = _own_adjacency(rows)
    _detach_neighbours(edit, slot)


def _own_adjacency(t):
    """Соседство «открытый край»: каждое ребро и угол ссылаются на вершины самого треугольника."""
    a, b, c = t[:, 0], t[:, 1], t[:, 2]
    return np.stack([a, b, c, a, b, b, c, c, a, a, b, c], 1).astype('u2')


def _detach_neighbours(edit, slot):
    """Треугольники вне слота, у которых соседом по ребру или углу была пластина, получают открытый край там."""
    rows = np.setdiff1d(np.arange(len(edit.tris)), slot.tri_rows)
    adj = edit.adj[rows]
    bad = np.isin(adj, slot.verts)
    if not bad.any():
        return
    for k in range(3):                 # пара вершин ребра заменяется целиком
        pair = bad[:, 3 + 2 * k] | bad[:, 4 + 2 * k]
        bad[:, 3 + 2 * k] = bad[:, 4 + 2 * k] = pair
    edit.adj[rows] = np.where(bad, _own_adjacency(edit.tris[rows]), adj)
