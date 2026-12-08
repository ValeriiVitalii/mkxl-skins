"""Общие помощники тестов «Друзы»: снимки буферов, простые фигуры, растеризация в атлас."""
import os
from types import SimpleNamespace

import numpy as np

from donor import ROOT
from mkx_package import Package

BACKUP = os.path.join(ROOT, 'backup', 'CHAR_Tremor_A.xxx')


def load_original():
    return Package.load(BACKUP)


def section_rows(edit, i):
    sec = edit.mesh.sections[i]
    return np.arange(sec.base_index // 3, sec.base_index // 3 + sec.triangles)


def copy_buffers(edit):
    streams = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in edit.streams.items()}
    return SimpleNamespace(sections=[(x.base_index, x.triangles) for x in edit.mesh.sections],
                           count=edit.streams['count'], streams=streams)


def tetrahedron():
    """Тетраэдр у левого плеча с плоскими гранями: 12 вершин, 4 треугольника, обход «наружу»."""
    c = np.array([-2.0, -30.0, 185.0])
    a = 5.0 / np.sqrt(8)
    corners = c + a * np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], 'f8')
    pos, nrm, tris, uv = [], [], [], []
    for f in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
        p = corners[list(f)]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        if np.dot(n, p.mean(0) - c) < 0:
            p, n = p[[0, 2, 1]], -n
        b = len(pos)
        pos += list(p)
        nrm += [n / np.linalg.norm(n)] * 3
        uv += [(0.1, 0.1), (0.2, 0.1), (0.1, 0.2)]
        tris.append((b, b + 1, b + 2))
    return np.array(pos, 'f4'), np.array(nrm, 'f4'), np.array(tris, 'i4'), np.array(uv, 'f4')


def body_after_relief(edit0):
    """Вершины тела (секции 2, 3, 6, 7) после чешуи на обе руки — в том же порядке действий, что druza_sketch.py."""
    import druza
    from druza_mesh import skin_and_others
    tris = edit0.tris
    P = druza.relieve_arms(edit0.P.copy(), *skin_and_others(edit0))[0]
    body = np.unique(np.concatenate([tris[section_rows(edit0, i)].ravel() for i in (2, 3, 6, 7)]))
    return P[body].astype('f8')


def outward_from_arm_axis(P):
    import druza
    out = np.zeros((len(P), 3), 'f4')
    for side in (-1, 1):
        sel = np.sign(P[:, 1]) == side
        a0, axis, *_ = druza.arm_frame(side)
        rel = P[sel].astype('f8') - a0
        rad = rel - np.outer(rel @ axis, axis)
        out[sel] = rad / np.maximum(np.linalg.norm(rad, axis=1, keepdims=True), 1e-9)
    return out


def raster(tris_uv, size, where=None):
    from druza_mesh import raster as _raster
    tris_uv = np.asarray(tris_uv)
    return _raster(tris_uv if where is None else tris_uv[where], size)


def raster_foreign(edit0, size, shrink=0):
    """Все треугольники секций 0–3, 6, 7 в атласе, кроме слотов обоих плеч; shrink — сжатие на столько точек."""
    from druza_mesh import foreign_tris_uv, erode
    mask = raster(foreign_tris_uv(edit0), size)
    return erode(mask, shrink) if shrink else mask


def _px(rect, size):
    u0, v0, u1, v1 = rect
    return int(np.floor(u0 * size)), int(np.floor(v0 * size)), int(np.ceil(u1 * size)), int(np.ceil(v1 * size))


def crop(image_or_mask, rect, size):
    x0, y0, x1, y1 = _px(rect, size)
    return np.asarray(image_or_mask)[y0:y1, x0:x1]


def rect_pixels(rect, size):
    x0, y0, x1, y1 = _px(rect, size)
    return max(x1 - x0, y1 - y0), min(x1 - x0, y1 - y0)


def union(a, b):
    return min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])
