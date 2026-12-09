"""Пробник: оси предплечья и голени, развёртка против (вдоль оси, угол), разброс радиуса по кольцам."""
import numpy as np

import gear_lib as gl
from donor import world_bones
from mkx_skelmesh import mesh_skeleton
from render import unpack_bones

e = gl.Edit.load(gl.ORIG, gl.BODY)
names, parents, q, t = mesh_skeleton(e.pkg, e.mesh)
B = world_bones(names, parents, q, t)[0]
for b in ('LeftArm', 'LeftForeArm', 'LeftForeArm_helper', 'LeftUpperForeArm_helper', 'LeftLowerForeArm_helper',
          'LeftElbow_helper', 'LeftElbowPoint_helper', 'LeftHand', 'LeftUpLeg', 'LeftLeg', 'LeftLegRoll', 'LeftFoot',
          'LeftKnee_helper', 'RightForeArm', 'RightHand', 'RightLeg', 'RightFoot'):
    if b in B:
        print(f'{b:26} {np.round(B[b], 2)}')
pieces = gl.components(e, gl.section_rows(e, 1))
for p, (a, b) in zip(pieces, (('RightLeg', 'RightFoot'), ('LeftLeg', 'LeftFoot'), ('LeftForeArm', 'LeftHand'), ('RightForeArm', 'RightHand'))):
    v = np.unique(e.tris[p])
    A, Bp = np.asarray(B[a]), np.asarray(B[b])
    d = (Bp - A) / np.linalg.norm(Bp - A)
    P = e.P[v].astype('f8')
    s = (P - A) @ d
    radial = P - A - s[:, None] * d
    r = np.linalg.norm(radial, axis=1)
    # базис вокруг оси
    ref = np.array([1.0, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 0, 1.0])
    e1 = ref - (ref @ d) * d; e1 /= np.linalg.norm(e1); e2 = np.cross(d, e1)
    th = np.arctan2(radial @ e2, radial @ e1)
    uv = e.UV[v, :2]
    print(f'== {a}: len {np.linalg.norm(Bp-A):.1f}, s {s.min():.1f}..{s.max():.1f}, r {r.min():.2f}..{r.max():.2f}')
    # корреляции
    for k, nm in ((0, 'u'), (1, 'v')):
        cs = np.corrcoef(uv[:, k], s)[0, 1]
        print(f'   corr({nm}, s) = {cs:.3f}; {nm} per cm along: {np.polyfit(s, uv[:, k], 1)[0]:.5f}')
    # угол против u
    cc = np.corrcoef(uv[:, 0], np.unwrap(np.sort(th)))[0, 1]
    # u-θ: где шов
    order = np.argsort(th)
    print('   theta vs u (bins):', [(round(float(x), 2), round(float(uv[(th >= x) & (th < x + 0.7), 0].mean()), 3)) for x in np.arange(-np.pi, np.pi, 0.7)])
    # кольца по s
    bins = np.arange(np.floor(s.min()), np.ceil(s.max()) + 1, 1.0)
    rows = []
    for lo in bins[:-1]:
        sel = (s >= lo) & (s < lo + 1)
        if sel.sum() > 5:
            rows.append((lo, sel.sum(), r[sel].mean(), r[sel].std(), r[sel].min(), r[sel].max()))
    print('   s    n   r_mean r_std r_min r_max')
    for x in rows:
        print('   %5.1f %3d %6.2f %5.2f %5.2f %5.2f' % x)
