"""Пробник: цвет соломы шляпы в атласе; делят ли точки плеч чужие треугольники (кроме зеркальной стороны)."""
import numpy as np

import gear_lib as gl
from mkx_package import Package
from render import unpack_bones

pkg = Package.load(gl.ORIG)
e = gl.Edit.load(pkg, gl.BODY)
h = gl.Edit.load(pkg, gl.HAT)
tex = gl.read_textures(pkg)
D = np.asarray(tex['Raiden_B_DIFF']).astype(int)
cone = gl.components(h, gl.section_rows(h, 0))[0]
hm = gl.texel_mask(h.UV[:, :2], h.tris[cone], 2048)
print('hat cone texels', hm.sum(), 'median rgb', np.median(D[hm], 0), 'p25', np.percentile(D[hm], 25, 0), 'p75', np.percentile(D[hm], 75, 0))
v0 = gl.section_verts(e, 0)
bmap = np.array(e.mesh.chunks[0].bone_map)
bi, bw = unpack_bones(e.SK[v0])
main = np.array(e.names)[bmap[np.minimum(bi[np.arange(len(v0)), bw.argmax(1)], len(bmap) - 1)]]
mine = v0[np.isin(main, [f'{s}{b}' for s in ('Left', 'Right') for b in ('Shoulder', 'Arm', 'ArmRoll_helper')])]
rows0 = gl.section_rows(e, 0)
my_rows = rows0[np.isin(e.tris[rows0], mine).any(1)]
print('my rows', len(my_rows))
allrows = np.arange(len(e.tris))
other = np.setdiff1d(allrows, my_rows)
other = other[(e.tris[other, 0] != e.tris[other, 1])]
mm = gl.texel_mask(e.UV[:, :2], e.tris[my_rows], 2048)
om = gl.texel_mask(e.UV[:, :2], e.tris[other], 2048)
hm_all = gl.texel_mask(h.UV[:, :2], h.tris, 2048)
print('my texels', mm.sum(), 'shared with other body tris', (mm & om).sum(), 'with hat', (mm & hm_all).sum())
# где пересечение: эрозия на 1
from PIL import Image, ImageFilter
er = np.asarray(Image.fromarray((om * 255).astype('u1')).filter(ImageFilter.MinFilter(3))) > 0
print('shared with eroded other', (mm & er).sum())
ys, xs = np.nonzero(mm & er)
if len(ys):
    print('примеры', list(zip(xs[:10], ys[:10])))

print('--- альбедо секций ---')
for sec in range(5):
    r = gl.section_rows(e, sec)
    msk = gl.texel_mask(e.UV[:, :2], e.tris[r], 2048)
    print(sec, 'median', np.median(D[msk], 0), 'p10', np.percentile(D[msk], 10, 0)[:3], 'p90', np.percentile(D[msk], 90, 0)[:3])

print('--- кто делит точки плеч ---')
sec_of_row = gl._row_sections(e, other)
allmain = np.array(e.names)[np.array([bmap[0]] * 0 + [0])] if False else None
vmain = {}
bi_all, bw_all = unpack_bones(e.SK)
ch_of = e.chunk_of(np.arange(len(e.P)))
def vbone(v):
    c = e.mesh.chunks[ch_of[v]]
    return e.names[c.bone_map[min(bi_all[v, bw_all[v].argmax()], len(c.bone_map) - 1)]]
stats = {}
for r in other:
    t = e.tris[r]
    tm = gl.texel_mask(e.UV[:, :2], t[None], 2048)
    k = (tm & mm).sum()
    if k:
        key = (int(gl._row_sections(e, np.array([r]))[0]), vbone(t[0]))
        stats[key] = stats.get(key, 0) + k
for k, v in sorted(stats.items(), key=lambda kv: -kv[1])[:25]:
    print(k, v)

print('--- только атлас Raiden_B_DIFF (секции 0-4) ---')
atlas_rows = np.concatenate([gl.section_rows(e, i) for i in range(5)])
other4 = np.setdiff1d(atlas_rows, my_rows)
om4 = gl.texel_mask(e.UV[:, :2], e.tris[other4], 2048)
er4 = np.asarray(Image.fromarray((om4 * 255).astype('u1')).filter(ImageFilter.MinFilter(3))) > 0
print('shared', (mm & om4).sum(), 'after erosion', (mm & er4).sum())
ys, xs = np.nonzero(mm & er4)
print(list(zip(xs[:20].tolist(), ys[:20].tolist())))

print('--- Pmsk под шляпой ---')
PM = np.asarray(gl.read_textures(pkg, ['Raiden_B_Pmsk'])['Raiden_B_Pmsk']).astype(int)
print('hat cone pmsk median', np.median(PM[hm], 0), 'mean', PM[hm].mean(0).round(1))
for sec in range(5):
    r = gl.section_rows(e, sec)
    msk = gl.texel_mask(e.UV[:, :2], e.tris[r], 2048)
    u, c = np.unique(PM[msk].reshape(-1, 4), axis=0, return_counts=True)
    top = np.argsort(-c)[:4]
    print(sec, [(tuple(u[i]), int(c[i])) for i in top])
