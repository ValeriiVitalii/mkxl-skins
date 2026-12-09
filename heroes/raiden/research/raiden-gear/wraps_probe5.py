"""Пробник: где кончаются рукав рубахи и штанина над обмотками, где начинаются кисть и таби;
гладкая подгонка радиуса r(s, угол) и остаток (рельеф витков)."""
import numpy as np

import gear_lib as gl
from donor import world_bones
from mkx_skelmesh import mesh_skeleton

np.seterr(all='ignore')
e = gl.Edit.load(gl.ORIG, gl.BODY)
names, parents, q, t = mesh_skeleton(e.pkg, e.mesh)
B = {k: np.asarray(v, 'f8') for k, v in world_bones(names, parents, q, t)[0].items()}


def frame(a, b, up):
    A, Bp = B[a], B[b]
    d = (Bp - A) / np.linalg.norm(Bp - A)
    e1 = up - (up @ d) * d
    e1 /= np.linalg.norm(e1)
    return A, d, e1, np.cross(d, e1)


def cyl(P, fr):
    A, d, e1, e2 = fr
    X = P - A
    s = X @ d
    rad = X - s[:, None] * d
    return s, np.linalg.norm(rad, axis=1), np.arctan2(rad @ e2, rad @ e1)


def basis(s, th, s0, s1, deg, harm):
    x = (2 * (s - s0) / (s1 - s0) - 1)
    cols = []
    for i in range(deg + 1):
        L = np.polynomial.legendre.Legendre.basis(i)(x)
        cols.append(L)
        for k in range(1, harm + 1):
            cols += [L * np.cos(k * th), L * np.sin(k * th)]
    return np.stack(cols, 1)


for label, (a, b, up, sec_other) in {'fore': ('LeftForeArm', 'LeftHand', np.array([0, 0, 1.0]), (0, 4)),
                                     'shin': ('LeftLeg', 'LeftFoot', np.array([1.0, 0, 0]), (0, 2))}.items():
    fr = frame(a, b, up)
    pieces = gl.components(e, gl.section_rows(e, 1))
    pv = [np.unique(e.tris[p]) for p in pieces]
    v = next(x for x in pv if gl.main_bone(e, x).startswith('Left') and (('Leg' in gl.main_bone(e, x)) == (label == 'shin')))
    s, r, th = cyl(e.P[v].astype('f8'), fr)
    print(f'== {label}: s {s.min():.1f}..{s.max():.1f}')
    for sec in sec_other:
        ov = gl.section_verts(e, sec)
        so, ro, _ = cyl(e.P[ov].astype('f8'), fr)
        near = (ro < 16) & (so > s.min() - 6) & (so < s.max() + 6)
        if near.any():
            print(f'   sec {sec}: near verts {near.sum()}, s {so[near].min():.1f}..{so[near].max():.1f}; '
                  f'r at s-range ends: {np.round(np.percentile(ro[near], [5, 50, 95]), 1)}')
            hist = np.histogram(so[near], bins=np.arange(np.floor(s.min()) - 6, s.max() + 7, 2))
            print('     hist', list(zip(hist[1][:-1].round(0).tolist(), hist[0].tolist())))
    for deg, harm in ((3, 2), (4, 3), (5, 4), (6, 4)):
        lo, hi = s.min() + 2.5, s.max() - 2.5
        sel = (s > lo - 1) & (s < hi + 1)
        M = basis(s[sel], th[sel], lo, hi, deg, harm)
        c, *_ = np.linalg.lstsq(M, r[sel], rcond=None)
        res = r[sel] - M @ c
        print(f'   fit deg {deg} harm {harm}: residual pct 1/5/50/95/99 {np.round(np.percentile(res, [1, 5, 50, 95, 99]), 2)} std {res.std():.3f}')
