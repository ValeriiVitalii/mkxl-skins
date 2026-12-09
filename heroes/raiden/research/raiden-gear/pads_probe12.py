"""Пробник: как близко к краске наплечников чужие острова атласа (разгон краски не должен встречаться с чужим)."""
import sys

import numpy as np
from PIL import Image, ImageFilter

import gear_lib as gl
import gear_pads as gp

built = sys.argv[1]
orig = gl.Edit.load(gl.ORIG, gl.BODY)
hat = gl.Edit.load(gl.ORIG, gl.HAT)
pads = gp.layout(orig)
f = gp.field(orig, pads, 2048)
core = np.zeros((2048, 2048), bool)
ch = f.e > -gp.SHADOW_W
core[f.ys[ch], f.xs[ch]] = True
mask = np.asarray(Image.open(gp.MASK)) > 0
mine = np.concatenate([pads.rows['Left'], pads.rows['Right']])
atlas = np.concatenate([gl.section_rows(orig, i) for i in gp.ATLAS_SECTIONS])
others = gl.texel_mask(orig.UV[:, :2], orig.tris[np.setdiff1d(atlas, mine)], 2048)
hatm = gl.texel_mask(hat.UV[:, :2], hat.tris, 2048)
own = gl.texel_mask(orig.UV[:, :2], orig.tris[mine], 2048)
print('mask', mask.sum(), 'core', core.sum(), 'bleed', (mask & ~core).sum())
for name, m in (('чужие треугольники тела', others & ~own), ('шляпа', hatm)):
    for r in (2, 4, 8, 12, 16):
        grown = np.asarray(Image.fromarray((mask * 255).astype('u1')).filter(ImageFilter.MaxFilter(2 * r + 1))) > 0
        print(name, f'в {r} точках от маски', (grown & m & ~own).sum())
