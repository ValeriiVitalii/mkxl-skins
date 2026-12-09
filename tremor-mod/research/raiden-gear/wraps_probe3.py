"""Пробник: видимость обмоток по длине, шов развёртки по углу, тыльная сторона кисти, сварка с другими секциями."""
import numpy as np

import gear_lib as gl
from donor import world_bones
from mkx_skelmesh import mesh_skeleton

np.seterr(all='ignore')
e = gl.Edit.load(gl.ORIG, gl.BODY)
names, parents, q, t = mesh_skeleton(e.pkg, e.mesh)
B = {k: np.asarray(v, 'f8') for k, v in world_bones(names, parents, q, t)[0].items()}
vis = gl._visibility()[gl.BODY]
pieces = gl.components(e, gl.section_rows(e, 1))
other = np.setdiff1d(np.arange(len(e.P)), gl.section_verts(e, 1))
okey = {tuple(x) for x in np.round(e.P[other], 3).tolist()}
for p, (a, b) in zip(pieces[1::2], (('LeftLeg', 'LeftFoot'), ('RightForeArm', 'RightHand'))):
    pass
for p in pieces:
    v = np.unique(e.tris[p])
    bone = gl.main_bone(e, v)
    side = 'Left' if e.P[v, 1].mean() < 0 else 'Right'
    a, b = (side + 'Leg', side + 'Foot') if 'Leg' in bone else (side + 'ForeArm', side + 'Hand')
    A, Bp = B[a], B[b]
    d = (Bp - A) / np.linalg.norm(Bp - A)
    P = e.P[v].astype('f8')
    s = (P - A) @ d
    welded = np.array([tuple(x) in okey for x in np.round(P, 3).tolist()])
    print(f'== {side} {a}: verts {len(v)} visible {vis[v].sum()} welded {welded.sum()} '
          f'welded s {np.round(np.percentile(s[welded], [0, 50, 100]), 1) if welded.any() else None}')
    for lo in np.arange(np.floor(s.min()), s.max(), 2.0):
        sel = (s >= lo) & (s < lo + 2)
        print(f'   s {lo:5.1f}: n {sel.sum():3d} vis {vis[v][sel].mean():.2f} welded {welded[sel].sum()}')
    # шов развёртки: вершины с одинаковым положением и разной v
    g = np.unique(np.round(P, 3), axis=0, return_inverse=True)[1].ravel()
    seam = np.zeros(len(v), bool)
    for k in np.unique(g):
        idx = np.where(g == k)[0]
        if len(idx) > 1 and np.ptp(e.UV[v[idx], 1]) > 1e-3:
            seam[idx] = True
    ref = np.array([0, 0, 1.0]) if 'Leg' not in bone else np.array([1.0, 0, 0])
    e1 = ref - (ref @ d) * d; e1 /= np.linalg.norm(e1); e2 = np.cross(d, e1)
    rad = P - A - s[:, None] * d
    th = np.degrees(np.arctan2(rad @ e2, rad @ e1))
    print(f'   seam verts {seam.sum()}, theta {np.round(np.percentile(th[seam], [0, 25, 50, 75, 100]), 0) if seam.any() else None}'
          f' (e1={np.round(e1, 2)}, e2={np.round(e2, 2)})')
    uv = e.UV[v, :2]
    for lo in range(-180, 180, 30):
        sel = (th >= lo) & (th < lo + 30) & ~seam
        if sel.any():
            print(f'     th {lo:4d}: v {uv[sel, 1].min():.3f}..{uv[sel, 1].max():.3f} mean {uv[sel, 1].mean():.3f}')
# кисть: плоскость ладони
for side in ('Left',):
    hv = gl.section_verts(e, 4)
    hv = hv[np.linalg.norm(e.P[hv] - B[side + 'Hand'], axis=1) < 12]
    hv = hv[e.P[hv, 1] < 0]
    P = e.P[hv].astype('f8')
    c = P.mean(0)
    w, V = np.linalg.eigh(np.cov((P - c).T))
    print('hand verts', len(hv), 'centroid', np.round(c, 1), 'eig', np.round(w, 2), 'thin axis', np.round(V[:, 0], 2))
    for bn in ('LeftHandThumb1', 'LeftHandIndex1', 'LeftHandMiddle1', 'LeftHandPinky1', 'LeftInHandPinky'):
        if bn in B:
            print('  ', bn, np.round(B[bn], 1))
