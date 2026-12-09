"""Пробник: рендер плеча с картой нормалей и затенением (A в Diff) — грубая проверка того, как Norm ляжет в игре.

Освещение то же, что у render.Canvas, но нормаль в точке — из Raiden_B_Norm в осях касательных вершин
(T вдоль +u, B = знак · N × T вдоль +v), как это делает шейдер с картой нормалей в осях касательных."""
import sys

import numpy as np
from PIL import Image

import gear_lib as gl
from mkx_package import Package
from render import Canvas

LIGHT = np.array([0.75, -0.35, 0.55])
LIGHT /= np.linalg.norm(LIGHT)


def frames(T):
    t = (T[:, 0:3].astype('f8') - 127.5) / 127.5
    n = (T[:, 4:7].astype('f8') - 127.5) / 127.5
    s = np.where(T[:, 7] >= 128, 1.0, -1.0)
    return t, n, s


def render(path, yaw, center, scale, pitch=0.0, size=520, use_norm=True, pose=None):
    m = gl.Model(path)
    e = gl.Edit.load(path, gl.BODY)
    tex = gl.read_textures(path, ['Raiden_B_DIFF', 'Raiden_B_Norm'])
    D = np.asarray(tex['Raiden_B_DIFF']).astype('f8') / 255
    Nm = (np.asarray(tex['Raiden_B_Norm']).astype('f8')[..., :3] - 127.5) / 127.5
    P, N, HP, HN = m.posed(pose)
    t, n, sg = frames(e.T)
    c = Canvas(size, size, center, scale, yaw=yaw, pitch=pitch)
    rot = c.rot.astype('f8')
    scr = c.project(P.astype('f4')).astype('f8')
    # без позы оси касательных не поворачиваются — для позы привязки это точно
    tw, nw = t @ rot.T, n @ rot.T
    lit = LIGHT
    rows = m.tris[np.concatenate([gl.section_rows(e, i) for i in range(5)])]
    for a, b, cc in rows:
        pa, pb, pc = scr[a], scr[b], scr[cc]
        x0, x1 = max(int(min(pa[0], pb[0], pc[0])), 0), min(int(max(pa[0], pb[0], pc[0])) + 1, size - 1)
        y0, y1 = max(int(min(pa[1], pb[1], pc[1])), 0), min(int(max(pa[1], pb[1], pc[1])) + 1, size - 1)
        if x0 > x1 or y0 > y1:
            continue
        den = (pb[1] - pc[1]) * (pa[0] - pc[0]) + (pc[0] - pb[0]) * (pa[1] - pc[1])
        if abs(den) < 1e-9:
            continue
        ys, xs = np.mgrid[y0:y1 + 1, x0:x1 + 1]
        px, py = xs + 0.5, ys + 0.5
        w0 = ((pb[1] - pc[1]) * (px - pc[0]) + (pc[0] - pb[0]) * (py - pc[1])) / den
        w1 = ((pc[1] - pa[1]) * (px - pc[0]) + (pa[0] - pc[0]) * (py - pc[1])) / den
        w2 = 1 - w0 - w1
        inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        if not inside.any():
            continue
        z = w0 * pa[2] + w1 * pb[2] + w2 * pc[2]
        sub = c.depth[y0:y1 + 1, x0:x1 + 1]
        ok = inside & (z > sub)
        if not ok.any():
            continue
        W = np.stack([w0[ok], w1[ok], w2[ok]], 1)
        idx = [a, b, cc]
        nn = W @ nw[idx]
        nn /= np.linalg.norm(nn, axis=1, keepdims=True)
        uv = W @ m.UV[idx]
        tx = (np.mod(uv[:, 0], 1) * 2047).astype(int)
        ty = (np.mod(uv[:, 1], 1) * 2047).astype(int)
        base = D[ty, tx, :3]
        ao = D[ty, tx, 3]
        if use_norm:
            tt = W @ tw[idx]
            tt -= nn * np.sum(tt * nn, 1, keepdims=True)
            tt /= np.maximum(np.linalg.norm(tt, axis=1, keepdims=True), 1e-9)
            s = sg[idx][np.argmax(W, 1)]
            bb = np.cross(nn, tt) * s[:, None]
            k = Nm[(np.mod(uv[:, 1], 1) * 4095).astype(int), (np.mod(uv[:, 0], 1) * 4095).astype(int)]
            nn = tt * k[:, :1] + bb * k[:, 1:2] + nn * k[:, 2:3]
            nn /= np.linalg.norm(nn, axis=1, keepdims=True)
        diff = np.clip(nn @ lit, 0, 1)
        shade = base * (0.32 * (0.4 + 0.6 * ao[:, None]) + 0.85 * diff[:, None])
        csub = c.color[y0:y1 + 1, x0:x1 + 1]
        csub[ok] = shade
        sub[ok] = z[ok]
    return c.image()


if __name__ == '__main__':
    built, out = sys.argv[1], sys.argv[2]
    cells = []
    for label, yaw, cen, sc, pitch in (('спереди', 0.0, (0, -22, 172), 12, 0.0), ('сбоку', -np.pi / 2, (0, -30, 168), 12, 0.0),
                                       ('3/4 сверху', -0.8, (0, -22, 172), 12, 0.4)):
        for path, tag in ((gl.ORIG, 'до'), (built, 'после')):
            cells.append((render(path, yaw, cen, sc, pitch), f'{label} {tag}, с Norm'))
        cells.append((render(built, yaw, cen, sc, pitch, use_norm=False), f'{label} после, без Norm'))
    gl.sheet(cells, 3, out, 'плечо с картой нормалей и затенением (грубая модель шейдера)')
