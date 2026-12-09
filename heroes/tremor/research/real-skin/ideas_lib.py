"""Общая часть эскизов «что добавить в Набор 1»: модель из собранного пакета, лепка, покраска атласа, кадр.

Черновик для показа идей: в игру отсюда ничего не идёт.
"""
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from donor import ROOT, load, world_bones    # первым: добавляет корень проекта в путь импорта
import mkx_texture
from mkx_skelmesh import mesh_skeleton
from render import Canvas, unpack_bones, unpack_normals
from tremor_parts import components

HERE = os.path.dirname(os.path.abspath(__file__))
SET1 = os.path.join(HERE, 'build', 'druza-skins', 'tremor-set1', 'CHAR_Tremor_A.xxx')
HIDDEN = ('TR_A_EyeFilm_MIC', 'TR_A_EyeLashes_MIC')
FONT = '/System/Library/Fonts/Supplemental/Arial.ttf'


class Model:
    def __init__(self, path=SET1):
        self.pkg, self.m, self.s, self.mats = load(path, 'Tremor_A')
        s = self.s
        self.P = s['positions'].astype('f8').copy()
        self.N = unpack_normals(s['tangents']).astype('f8')
        self.UV = s['uv'][:s['count'], :2].astype('f8')
        self.pm = s['point_map']
        self.idx = np.array(self.m.indices)
        tex = mkx_texture.read_texture(self.pkg, 'Tremor_A1_Diff')
        self.tex = np.asarray(mkx_texture.decode_mip(self.pkg, tex.mips[0]).convert('RGB')).astype('f4')
        self.eyes = Image.open(os.path.join(ROOT, 'out', 'Tremor_A_EyesMouth_Diff.png'))
        self.names, parents, q, t = mesh_skeleton(self.pkg, self.m)
        self.bones = world_bones(self.names, parents, q, t)[0]
        self.extras = []      # (позиции, нормали, треугольники, uv, spec, emissive) — детали поверх модели
        self.emissive = {}    # номер секции -> (строки треугольников, сила) для свечения

    def copy(self):
        c = object.__new__(Model)
        c.__dict__.update(self.__dict__)
        c.P, c.N, c.tex = self.P.copy(), self.N.copy(), self.tex.copy()
        c.extras, c.emissive = list(self.extras), dict(self.emissive)
        return c

    def pose(self, degrees):
        """Копия с руками, опущенными на degrees градусов (детали из extras не двигаются)."""
        from pose_check_lib import posed
        c = self.copy()
        P, N = posed(self.pkg, self.m, self.s, degrees, positions=self.P, normals=self.N)
        c.P, c.N = P.astype('f8'), N.astype('f8')
        return c

    def tris(self, sec):
        x = self.m.sections[sec]
        return self.idx[x.base_index:x.base_index + x.triangles * 3].reshape(-1, 3)

    def verts(self, *secs):
        return np.unique(np.concatenate([self.tris(i).ravel() for i in secs]))

    def parts(self, sec):
        """Отдельные куски секции с главной костью каждого: [(треугольники, вершины, кость)]."""
        bmap = np.array(self.m.chunks[self.m.sections[sec].chunk].bone_map)
        bi, bw = unpack_bones(self.s['skin'])
        out = []
        for tt in components(self.m, self.s, sec):
            v = np.unique(tt)
            w = np.zeros(len(self.names))
            for k in range(4):
                np.add.at(w, bmap[bi[v, k]], bw[v, k])
            out.append((tt, v, self.names[int(w.argmax())]))
        return out

    def rock(self):
        """Участок атласа с камнем: середина развёртки левого предплечья (как в druza_paint.rock_rect)."""
        P0 = self.s['positions']
        body = self.verts(2, 3, 6, 7)
        fore = body[(np.abs(P0[body, 1]) > 62) & (np.abs(P0[body, 1]) < 78) & (P0[body, 1] < 0)]
        fuv = np.mod(self.UV[fore], 1.0)
        return np.percentile(fuv, 25, axis=0), np.percentile(fuv, 75, axis=0)

    def renormal(self, secs, moved):
        """Нормали сдвинутых вершин — по новой форме; вершины одной точки (швы развёртки) получают общую."""
        P0 = self.s['positions']
        tris = np.concatenate([self.tris(i) for i in secs]).astype('i8')
        face = -np.cross(self.P[tris[:, 1]] - self.P[tris[:, 0]], self.P[tris[:, 2]] - self.P[tris[:, 0]])
        g = np.unique(np.round(P0, 3), axis=0, return_inverse=True)[1].ravel()
        acc = np.zeros((g.max() + 1, 3))
        for k in range(3):
            np.add.at(acc, g[tris[:, k]], face)
        touched = tris[moved[tris].any(1)]
        aff = np.where(np.isin(g, np.unique(g[touched])) & np.isin(np.arange(len(g)), np.unique(tris)))[0]
        n = acc[g[aff]]
        self.N[aff] = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)

    def paint(self, tris, weight, local, fn):
        """Красит атлас под треугольниками tris. weight [n] — сила на вершину, local [n, k] — свои координаты
        вершины; fn(старый цвет [q, 3], local [q, k]) -> новый цвет [q, 3]."""
        S = self.tex.shape[0]
        tuv = self.UV[tris]
        tuv = (tuv - np.floor(tuv.min(axis=1, keepdims=True))) * S
        img = Image.new('I', (S, S), 0)
        d = ImageDraw.Draw(img)
        for i, t in enumerate(tuv):
            d.polygon([tuple(p) for p in t], fill=i + 1, outline=i + 1)
        ids = np.asarray(img)
        ys, xs = np.nonzero(ids)
        t = ids[ys, xs] - 1
        p = np.stack([xs + 0.5, ys + 0.5], 1)
        A, B, C = tuv[t, 0], tuv[t, 1], tuv[t, 2]
        v0, v1, v2 = B - A, C - A, p - A
        den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
        den = np.where(np.abs(den) > 1e-9, den, 1e-9)
        b1 = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den
        b2 = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
        bary = np.clip(np.stack([1 - b1 - b2, b1, b2], 1), 0, 1)
        bary /= np.maximum(bary.sum(1, keepdims=True), 1e-9)
        vv = tris[t]
        w = np.sum(bary * weight[vv], axis=1)
        loc = np.einsum('qk,qkc->qc', bary, local[vv])
        old = self.tex[ys, xs]
        new = fn(old, loc)
        self.tex[ys, xs] = old * (1 - w[:, None]) + new * w[:, None]

    def rock_color(self, a, b, tile=16.0, gain=1.0):
        """Цвет камня в точках с координатами a, b (см): зеркальный повтор куска каменного предплечья."""
        lo, hi = self.rock()
        tw = lambda x: 1 - np.abs(np.mod(x, 2) - 1)
        uv = lo + np.stack([tw(a / tile), tw(b / tile)], 1) * (hi - lo)
        S = self.tex.shape[0]
        x, y = uv[:, 0] * S - 0.5, uv[:, 1] * S - 0.5
        x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
        fx, fy = (x - x0)[:, None], (y - y0)[:, None]
        g = lambda yy, xx: self.tex0[np.clip(yy, 0, S - 1), np.clip(xx, 0, S - 1)]
        return (g(y0, x0) * (1 - fx) * (1 - fy) + g(y0, x0 + 1) * fx * (1 - fy)
                + g(y0 + 1, x0) * (1 - fx) * fy + g(y0 + 1, x0 + 1) * fx * fy) * gain

    @property
    def tex0(self):
        if '_tex0' not in self.__dict__:
            self.__dict__['_tex0'] = self.tex.copy()
        return self.__dict__['_tex0']

    def shot(self, yaw, center, scale, size=(760, 760), pitch=0.0, ss=2, glow=False, dim=1.0):
        w, h = size[0] * ss, size[1] * ss
        tex = Image.fromarray(np.clip(self.tex, 0, 255).astype('u1'))
        P, N, UV = self.P.astype('f4'), self.N.astype('f4'), self.UV.astype('f4')

        def scene(c, only_glow):
            for i, sec in enumerate(self.m.sections):
                name = self.mats[sec.material]
                if name in HIDDEN:
                    continue
                t = self.tris(i)
                rows, power = self.emissive.get(i, (np.zeros(0, int), 0.0))
                lit = np.zeros(len(t), bool)
                lit[rows] = True
                if only_glow:
                    c.draw(P, N, t[~lit], color=(0, 0, 0))
                    if lit.any():
                        c.draw(P, N, t[lit], UV, tex, emissive=power)
                    continue
                c.draw(P, N, t[~lit], UV, self.eyes if 'Eyes' in name else tex, spec=0.25 if 'Metal' in name else 0)
                if lit.any():
                    c.draw(P, N, t[lit], UV, tex, emissive=power if glow else 0.0)
            for ep, en, et, euv, spec, em in self.extras:
                if only_glow:
                    c.draw(ep, en, et, color=(0, 0, 0))
                else:
                    c.draw(ep, en, et, euv, tex, spec=spec, emissive=em)

        c = Canvas(w, h, center, scale * ss, yaw=yaw, pitch=pitch)
        scene(c, False)
        img = np.asarray(c.image()).astype('f4') * dim
        if glow:
            from PIL import ImageFilter
            g = Canvas(w, h, center, scale * ss, yaw=yaw, pitch=pitch, bg=(0, 0, 0))
            scene(g, True)
            gi = g.image()
            for r, k in ((5 * ss, 0.30), (16 * ss, 0.35), (44 * ss, 0.35)):
                img += np.asarray(gi.filter(ImageFilter.GaussianBlur(r))).astype('f4') * k
        out = Image.fromarray(np.clip(img, 0, 255).astype('u1'))
        return out.resize(size, Image.LANCZOS)


def sheet(cells, cols, path, title=None):
    """cells: [(картинка, подпись)]. Подпись — в плашке над картинкой."""
    w, h = cells[0][0].size
    bar = 46
    rows = (len(cells) + cols - 1) // cols
    top = 60 if title else 0
    out = Image.new('RGB', (w * cols, top + (h + bar) * rows), (16, 17, 21))
    d = ImageDraw.Draw(out)
    if title:
        d.text((18, 12), title, font=ImageFont.truetype(FONT, 32), fill=(245, 245, 245))
    f = ImageFont.truetype(FONT, 24)
    for k, (img, label) in enumerate(cells):
        x, y = (k % cols) * w, top + (k // cols) * (h + bar)
        d.text((x + 16, y + 9), label, font=f, fill=(215, 215, 215))
        out.paste(img, (x, y + bar))
    out.save(path, quality=90)
    return path


def vnoise3(p, freq, seed):
    """Плавный шум 0..1 в точках p [n, 3]."""
    rng = np.random.default_rng(seed)
    g = rng.random((32, 32, 32))
    q = p * freq
    i = np.floor(q).astype(int)
    f = q - i
    f = f * f * (3 - 2 * f)
    out = 0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                wgt = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dz else 1 - f[:, 2])
                out = out + wgt * g[(i[:, 0] + dx) % 32, (i[:, 1] + dy) % 32, (i[:, 2] + dz) % 32]
    return out
