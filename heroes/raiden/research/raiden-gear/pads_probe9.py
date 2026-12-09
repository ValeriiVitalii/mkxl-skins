"""Пробник: участки атласа Diff и Norm под наплечником до и после (рукав, грудь, спина)."""
import sys

from PIL import Image

import gear_lib as gl

built, out = sys.argv[1], sys.argv[2]
a, b = gl.read_textures(gl.ORIG, ['Raiden_B_DIFF', 'Raiden_B_Norm']), gl.read_textures(built, ['Raiden_B_DIFF', 'Raiden_B_Norm'])
boxes = {'рукав': (0.26, 0.74, 0.56, 0.90), 'грудь': (0.52, 0.0, 0.80, 0.14), 'спина': (0.58, 0.47, 0.86, 0.66)}
cells = []
for label, (u0, v0, u1, v1) in boxes.items():
    for tex, tag in ((a, 'до'), (b, 'после')):
        for n in ('Raiden_B_DIFF', 'Raiden_B_Norm'):
            im = tex[n]
            S = im.size[0]
            crop = im.crop((int(u0 * S), int(v0 * S), int(u1 * S), int(v1 * S))).convert('RGB')
            crop = crop.resize((700, int(700 * (v1 - v0) / (u1 - u0))), Image.LANCZOS)
            canvas = Image.new('RGB', (700, 480), (16, 17, 21))
            canvas.paste(crop, (0, 0))
            cells.append((canvas, f'{label} {n[9:]} {tag}'))
gl.sheet(cells, 4, out, 'атлас под наплечником')
