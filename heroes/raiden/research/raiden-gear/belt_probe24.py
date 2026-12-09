"""Проба: развёртка сирот латки зеркалом вниз от кольца, против полос от вырожденной развёртки."""
import copy
import numpy as np
from PIL import Image
import gear_lib as gl
import gear_belt as gb
from render import unpack_normals

OUTDIR = 'build/probe/belt/'


def mirrored(e, res):
    P = e.P.astype('f8')
    UV = e.UV[:, :2].astype('f8') * 2048
    N = unpack_normals(e.T).astype('f8')
    t = e.tris
    live = ~((t[:, 0] == t[:, 1]) & (t[:, 1] == t[:, 2]))
    live[res.patch_rows] = False
    live[res.placed_rows] = False
    sec0 = np.zeros(len(t), bool)
    sec0[gl.section_rows(e, 0)] = True
    own = np.where(live & sec0)[0]
    patch = e.tris[res.patch_rows].astype('i8')
    orph = set(res.orphans.tolist())
    out = {}
    for v in res.orphans.tolist():
        near = [w for w in np.unique(patch[(patch == v).any(1)]).tolist() if w not in orph]
        w = min(near, key=lambda w: (float(np.linalg.norm(P[w] - P[v])), w))
        rows = own[(t[own] == w).any(1)]
        # J: 3D -> UV по треугольникам у w (наименьшие квадраты по рёбрам)
        A, B = [], []
        for r in rows:
            a, b, c = t[r].astype('i8')
            for x, y in ((a, b), (a, c)):
                A.append(P[y] - P[x]); B.append(UV[y] - UV[x])
        A, B = np.array(A), np.array(B)
        J = np.linalg.lstsq(A, B, rcond=None)[0].T   # 2x3
        d = P[v] - P[w]
        tang = np.cross([0, 0, 1.0], N[w]); tang /= np.linalg.norm(tang)
        dt = (d @ tang) * tang
        out[v] = UV[w] + J @ dt - J @ (d - dt)
    return out


if __name__ == '__main__':
    orig = gb._orig_edit(gl.BODY)
    e = gl.Edit.load(gl.ORIG, gl.BODY)
    res = gb.apply(e, orig)
    m = mirrored(e, res)
    uv = np.array([m[v] for v in res.orphans.tolist()])
    print('сироты, uv px', uv.min(0).round(1), uv.max(0).round(1))
    # покрытие латки до/после
    import test_gear_belt as T
    e2 = copy.deepcopy(e)
    for v, q in m.items():
        e2.UV[v, :2] = (q / 2048).astype(e2.UV.dtype)
    pm = T.mask_of(e2, res.patch_rows, 2048)
    t = e.tris
    live = ~((t[:, 0] == t[:, 1]) & (t[:, 1] == t[:, 2]))
    live[res.patch_rows] = False
    live[res.placed_rows] = False
    sec0 = np.zeros(len(t), bool); sec0[gl.section_rows(e, 0)] = True
    drawn0 = T.mask_of(orig, np.where(live & sec0)[0], 2048)
    print('точек латки', pm.sum(), 'вне штанов', (pm & ~drawn0).sum(), 'на бумаге', (pm & gb.paper_mask()).sum(),
          'на жгуте', (pm & gb.rope_mask(orig)).sum())
    # площадь развёртки латки к площади в см
    Pp = e2.P.astype('f8'); U = e2.UV[:, :2].astype('f8') * 2048
    tr = e2.tris[res.patch_rows].astype('i8')
    a3 = np.linalg.norm(np.cross(Pp[tr[:, 1]] - Pp[tr[:, 0]], Pp[tr[:, 2]] - Pp[tr[:, 0]]), axis=1) / 2
    a2 = np.abs(np.cross(U[tr[:, 1]] - U[tr[:, 0]], U[tr[:, 2]] - U[tr[:, 0]])) / 2
    print('плотность латки, точек/см: мин', np.sqrt(a2 / a3).min().round(2), 'медиана', np.median(np.sqrt(a2 / a3)).round(2))
    # кадр 45°
    b = gl.Model(gb.OUT)
    b2 = copy.copy(b); b2.UV = b.UV.copy()
    for v, q in m.items():
        b2.UV[v] = q / 2048
    pose = gb.SHEET_POSES['apron_45']
    kw = dict(yaw=0.35, center=gb.UNDER[0], scale=gb.UNDER[1], pitch=-0.75, pose=pose)
    cut = dict(pose=pose, yaw=0.35, pitch=-0.75)
    ims = [gb._culled(x, **cut).shot(size=(560, 560), **kw) for x in (b, b2)]
    pose = gb.SHEET_POSES['apron_up']
    kw = dict(kw, pose=pose); cut = dict(cut, pose=pose)
    ims += [gb._culled(x, **cut).shot(size=(560, 560), **kw) for x in (b, b2)]
    W = Image.new('RGB', (560 * 4, 560))
    for i, im in enumerate(ims):
        W.paste(im, (560 * i, 0))
    W.save(OUTDIR + 'probe24.jpg', quality=92)
