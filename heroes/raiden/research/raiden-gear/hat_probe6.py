"""Пробник: какие секции тела делят точки атласа с каркасом шляпы; белая ткань рубахи; время записи текстур."""
import time

import numpy as np

import gear_lib as gl
from mkx_package import Package

pkg = Package.load(gl.ORIG)
e = gl.Edit.load(pkg, gl.HAT)
b = gl.Edit.load(pkg, gl.BODY)
parts = gl.components(e, gl.section_rows(e, 0))
S = 2048
frame = np.concatenate([parts[1], parts[4], parts[5]])
mf = gl.texel_mask(e.UV[:, :2], e.tris[frame], S)
m = gl.Model(gl.ORIG)
for i, sec in enumerate(b.mesh.sections):
    rows = gl.section_rows(b, i)
    ms = gl.texel_mask(b.UV[:, :2], b.tris[rows], S)
    print(i, m.mats[sec.material], 'точек', ms.sum(), 'общих с каркасом', np.sum(ms & mf))

D = np.asarray(gl.read_textures(pkg, ['Raiden_B_DIFF'])['Raiden_B_DIFF']).astype('f8')
# белая ткань рубахи: секция 0, треугольники на груди и животе спереди (x > 10, 110 < z < 150)
rows = gl.section_rows(b, 0)
c = b.P[b.tris[rows]].mean(1)
sel = rows[(c[:, 0] > 10) & (c[:, 2] > 100) & (c[:, 2] < 150) & (np.abs(c[:, 1]) > 8)]
ms = gl.texel_mask(b.UV[:, :2], b.tris[sel], S)
print('рубаха спереди: точек', ms.sum(), 'медиана', np.median(D[ms], 0), 'p25', np.percentile(D[ms], 25, 0), 'p75', np.percentile(D[ms], 75, 0))
sel = rows[(c[:, 0] > 12) & (c[:, 2] > 70) & (c[:, 2] < 100)]
ms = gl.texel_mask(b.UV[:, :2], b.tris[sel], S)
print('фартук: точек', ms.sum(), 'медиана', np.median(D[ms], 0))
t0 = time.time()
img = gl.read_textures(pkg, ['Raiden_B_Norm'])['Raiden_B_Norm']
a = np.asarray(img).copy()
a[3000:3010, 3000:3010] = (128, 128, 255, 255)
from PIL import Image
n = gl.write_textures(pkg, {'Raiden_B_Norm': Image.fromarray(a)})
print('Norm запись', n, f'{time.time() - t0:.1f} с')
