"""Проба: развёртка сирот латки — отражение родной развёртки через нижнее кольцо (в атласе)."""
import copy
import glob
import numpy as np
from PIL import Image
import gear_lib as gl
import gear_belt as gb

OUTDIR = 'build/probe/belt/'


def reflected(orig, e, res, drop=2.0):
    P = orig.P.astype('f8')
    U0 = orig.UV[:, :2].astype('f8') * 2048
    patch = e.tris[res.patch_rows].astype('i8')
    orph = set(res.orphans.tolist())
    nb = {}
    for a, b, c in patch.tolist():
        for x, y in ((a, b), (b, c), (c, a)):
            nb.setdefault(x, set()).add(y); nb.setdefault(y, set()).add(x)
    ring = sorted(v for v in nb if v not in orph)
    out = {}
    for v in res.orphans.tolist():
        low = [w for w in nb[v] if w not in orph and P[w, 2] < P[v, 2] - drop]
        if not low:
            low = [w for w in nb[v] if w not in orph]
        a = min(low, key=lambda w: (np.linalg.norm(U0[w] - U0[v]), w))
        # вторая точка прямой — ближайшая к a вершина кольца, ниже v
        cand = [w for w in ring if w != a and P[w, 2] < P[v, 2] - drop and np.linalg.norm(U0[w] - U0[a]) > 1]
        b = min(cand, key=lambda w: (np.linalg.norm(U0[w] - U0[a]), w))
        d = U0[b] - U0[a]; d /= np.linalg.norm(d)
        r = U0[v] - U0[a]
        foot = U0[a] + (r @ d) * d
        out[v] = 2 * foot - U0[v]
    return out


def stats(orig, e, res, m, label):
    import test_gear_belt as T
    e2 = copy.deepcopy(e)
    for v, q in m.items():
        e2.UV[v, :2] = (q / 2048).astype(e2.UV.dtype)
    Pp = e2.P.astype('f8'); U = e2.UV[:, :2].astype('f8') * 2048
    tr = e2.tris[res.patch_rows].astype('i8')
    a3 = np.linalg.norm(np.cross(Pp[tr[:, 1]] - Pp[tr[:, 0]], Pp[tr[:, 2]] - Pp[tr[:, 0]]), axis=1) / 2
    cr = np.cross(U[tr[:, 1]] - U[tr[:, 0]], U[tr[:, 2]] - U[tr[:, 0]]) / 2
    U0 = orig.UV[:, :2].astype('f8') * 2048
    cr0 = np.cross(U0[tr[:, 1]] - U0[tr[:, 0]], U0[tr[:, 2]] - U0[tr[:, 0]]) / 2
    dens = np.sqrt(np.abs(cr) / a3)
    pm = T.mask_of(e2, res.patch_rows, 2048)
    t = e.tris
    live = ~((t[:, 0] == t[:, 1]) & (t[:, 1] == t[:, 2])); live[res.patch_rows] = False; live[res.placed_rows] = False
    sec0 = np.zeros(len(t), bool); sec0[gl.section_rows(e, 0)] = True
    pants = T.mask_of(orig, np.where(live & sec0)[0], 2048)
    spent = T.mask_of(orig, res.spent_rows, 2048)
    other = np.zeros_like(pm)
    for f in glob.glob('build/masks/*.png'):
        if 'belt' not in f:
            mk = np.asarray(Image.open(f).convert('L')) > 0
            if mk.shape[0] != 2048:
                mk = mk.reshape(2048, mk.shape[0] // 2048, 2048, -1).any((1, 3))
            other |= mk
    print(label, 'плотность мин/медиана', dens.min().round(2), np.median(dens).round(2),
          'перевёрнутых', int((np.sign(cr) != np.sign(cr0)).sum()), 'из', len(tr),
          '| точек', pm.sum(), 'вне штанов и забранного', (pm & ~pants & ~spent).sum(),
          'на бумаге', (pm & gb.paper_mask()).sum(), 'на жгуте', (pm & gb.rope_mask(orig)).sum(),
          'на чужих масках', (pm & other).sum(), 'в забранном', (pm & spent).sum())
    return e2


if __name__ == '__main__':
    orig = gb._orig_edit(gl.BODY)
    e = gl.Edit.load(gl.ORIG, gl.BODY)
    res = gb.apply(e, orig)
    m = reflected(orig, e, res)
    stats(orig, e, res, {v: e.UV[v, :2].astype('f8') * 2048 for v in res.orphans.tolist()}, 'стянуто ')
    stats(orig, e, res, m, 'отражено')
    b = gl.Model(gb.OUT)
    b2 = copy.copy(b); b2.UV = b.UV.copy()
    for v, q in m.items():
        b2.UV[v] = q / 2048
    ims = []
    for name in ('apron_45', 'apron_up'):
        pose = gb.SHEET_POSES[name]
        kw = dict(yaw=0.35, center=gb.UNDER[0], scale=gb.UNDER[1], pitch=-0.75, pose=pose)
        cut = dict(pose=pose, yaw=0.35, pitch=-0.75)
        ims += [gb._culled(x, **cut).shot(size=(560, 560), **kw) for x in (b, b2)]
    W = Image.new('RGB', (560 * 4, 560))
    for i, im in enumerate(ims):
        W.paste(im, (560 * i, 0))
    W.save(OUTDIR + 'probe25.jpg', quality=92)
