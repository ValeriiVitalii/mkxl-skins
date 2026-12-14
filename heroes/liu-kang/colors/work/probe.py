import sys, colorsys
import numpy as np
from PIL import Image
im = np.asarray(Image.open(sys.argv[1]).convert('RGB')).astype(float)/255
for spec in sys.argv[2:]:
    name, x, y = spec.split(':'); x=int(x); y=int(y)
    p = im[y-4:y+5, x-4:x+5].reshape(-1,3).mean(0)
    h,s,v = colorsys.rgb_to_hsv(*p)
    print(f"{name:12s} ({x},{y}) rgb=({p[0]*255:.0f},{p[1]*255:.0f},{p[2]*255:.0f}) h={h*360:.0f} s={s:.2f} v={v:.2f}")
