"""Пробник пояса: где в атласе лежат обхват, концы, окантовки секции 3 и ткань фартука (секция 0)."""
import numpy as np
from PIL import Image, ImageDraw

import gear_lib as gl
from render import unpack_bones

OUT = 'build/probe/belt/atlas.png'
e = gl.Edit.load(gl.ORIG, gl.BODY)
tex = gl.read_textures(gl.ORIG)
img = tex['Raiden_B_DIFF'].convert('RGB')
S = 2048
d = ImageDraw.Draw(img)
rows3 = gl.section_rows(e, 3)
pieces = gl.components(e, rows3)
bmap3 = np.array(e.mesh.chunks[3].bone_map)
belt = pieces[0]
bi, bw = unpack_bones(e.SK)
tassle = np.zeros(len(e.P), bool)
for v in gl.section_verts(e, 3):
    tassle[v] = any('Tassle' in e.names[bmap3[bi[v, k]]] and bw[v, k] > 0 for k in range(4))
cols = {'band': (255, 0, 0), 'tail': (0, 255, 0), 'trim': (0, 128, 255), 'collar': (255, 0, 255)}
for name, rows in (('trim', pieces[1]), ('collar', pieces[2])):
    for t in e.tris[rows]:
        d.polygon([tuple(np.mod(e.UV[v, :2], 1) * S) for v in t], outline=cols[name])
for t in e.tris[belt]:
    name = 'tail' if tassle[t].any() else 'band'
    d.polygon([tuple(np.mod(e.UV[v, :2], 1) * S) for v in t], outline=cols[name])
img.save(OUT)
print(OUT)
small = img.resize((1024, 1024))
small.save(OUT.replace('.png', '_small.png'))
# числа: развёртка обхвата и концов
v_t = np.unique(e.tris[belt][tassle[e.tris[belt]].any(1)])
v_b = np.setdiff1d(np.unique(e.tris[belt]), v_t)
for nm, v in (('band', v_b), ('tail', v_t)):
    uv = e.UV[v, :2]
    print(nm, len(v), 'u', uv[:, 0].min(), uv[:, 0].max(), 'v', uv[:, 1].min(), uv[:, 1].max(), 'z', e.P[v, 2].min(), e.P[v, 2].max())
