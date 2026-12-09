"""Маленький программный рендер (z-буфер, ортографическая камера) для проверки мешей без запуска игры."""
import numpy as np
from PIL import Image


def unpack_normals(tangents):
    n = (tangents[:, 4:7].astype('f4') - 127.5) / 127.5
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)


def unpack_bones(skin):
    """Индексы костей (4×10 бит в первых пяти байтах) и веса (три байта, четвёртый — остаток до 255)."""
    v = np.zeros(len(skin), 'u8')
    for i in range(5):
        v |= skin[:, i].astype('u8') << np.uint64(8 * i)
    idx = np.stack([(v >> np.uint64(10 * i)) & np.uint64(0x3ff) for i in range(4)], 1).astype('i4')
    w = skin[:, 5:8].astype('f4')
    w = np.concatenate([w, 255 - w.sum(1, keepdims=True)], 1) / 255
    return idx, w


class Canvas:
    def __init__(self, width, height, center, scale, yaw=0.0, pitch=0.0, bg=(24, 26, 32)):
        self.w, self.h, self.scale = width, height, scale
        self.color = np.empty((height, width, 3), 'f4')
        self.color[:] = np.array(bg, 'f4') / 255
        self.depth = np.full((height, width), -1e9, 'f4')
        cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
        # мир: X — вперёд, Y — вбок, Z — вверх; камера смотрит против X
        rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], 'f4')
        ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], 'f4')
        self.rot = ry @ rz
        self.center = np.array(center, 'f4')
        self.light = np.array([0.75, -0.35, 0.55], 'f4')
        self.light /= np.linalg.norm(self.light)

    def project(self, pts):
        p = (pts - self.center) @ self.rot.T
        return np.stack([self.w / 2 + p[:, 1] * self.scale, self.h / 2 - p[:, 2] * self.scale, p[:, 0]], 1)

    def draw(self, positions, normals, tris, uv=None, texture=None, color=(0.7, 0.7, 0.7), emissive=0.0,
             spec=0.0, alpha=1.0):
        scr = self.project(positions)
        nrm = normals @ self.rot.T
        lit_dir = self.light
        tris = np.asarray(tris).reshape(-1, 3)
        tex = None if texture is None else np.asarray(texture.convert('RGB'), 'f4') / 255
        col = np.array(color, 'f4')
        for a, b, c in tris:
            pa, pb, pc = scr[a], scr[b], scr[c]
            x0 = max(int(min(pa[0], pb[0], pc[0])), 0)
            x1 = min(int(max(pa[0], pb[0], pc[0])) + 1, self.w - 1)
            y0 = max(int(min(pa[1], pb[1], pc[1])), 0)
            y1 = min(int(max(pa[1], pb[1], pc[1])) + 1, self.h - 1)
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
            sub = self.depth[y0:y1 + 1, x0:x1 + 1]
            ok = inside & (z > sub)
            if not ok.any():
                continue
            n = w0[..., None] * nrm[a] + w1[..., None] * nrm[b] + w2[..., None] * nrm[c]
            n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-6)
            diff = np.clip(n @ lit_dir, 0, 1)
            rim = np.clip(1 - np.abs(n[..., 0]), 0, 1) ** 3
            if tex is not None:
                t = w0[..., None] * uv[a] + w1[..., None] * uv[b] + w2[..., None] * uv[c]
                tx = (np.mod(t[..., 0], 1) * (tex.shape[1] - 1)).astype(int)
                ty = (np.mod(t[..., 1], 1) * (tex.shape[0] - 1)).astype(int)
                base = tex[ty, tx]
            else:
                base = np.broadcast_to(col, n.shape)
            half = lit_dir + np.array([1, 0, 0], 'f4')
            half /= np.linalg.norm(half)
            sp = spec * np.clip(n @ half, 0, 1) ** 24
            shade = base * (0.32 + 0.85 * diff[..., None]) + sp[..., None] + 0.10 * rim[..., None] + emissive * base
            csub = self.color[y0:y1 + 1, x0:x1 + 1]
            if alpha < 1:
                shade = shade * alpha + csub * (1 - alpha)
            csub[ok] = shade[ok]
            if alpha >= 1:
                sub[ok] = z[ok]

    def image(self):
        return Image.fromarray((np.clip(self.color, 0, 1) * 255).astype('u1'))
