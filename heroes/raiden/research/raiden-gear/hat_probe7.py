"""Обе вещи на шляпе вместе (гребень, потом талисманы): лист img/set1_crest_with_ofuda.jpg — каркас без верхнего
кольца и перемычек снизу, кадр с камеры первого игрока, общий вид спереди, сзади справа и в позах."""
import os

import numpy as np

import gear_crest as gc
import gear_hat as gh
import gear_lib as gl
import gear_ofuda as go

OUT = os.path.join(gl.BUILD, 'items', 'crest', 'with-ofuda', gl.CHAR)
SHEET = os.path.join(gl.IMG, 'set1_crest_with_ofuda.jpg')

if __name__ == '__main__':
    built = go.build(OUT, gc.OUT if os.path.exists(gc.OUT) else gc.build(gc.OUT, gl.ORIG))
    views = [('как с камеры первого игрока', gh.P1_VIEW),
             ('3/4 спереди справа', dict(yaw=-0.7, pitch=0.1)),
             ('сзади справа', dict(yaw=-3 * np.pi / 4)),
             ('снизу спереди: каркас', dict(yaw=0.0, pitch=-0.45)),
             ('3/4 снизу: каркас', dict(yaw=0.9, pitch=-0.6)),
             ('снизу (тело ниже 190 см убрано)', dict(yaw=0.0, pitch=-np.pi / 2, cut=190.0)),
             ('снизу: тело ниже 203,5 см убрано', dict(yaw=0.0, pitch=-np.pi / 2, cut=203.5)),
             ('руки вверх, сзади справа', dict(yaw=-2.2, center=(-2, 0, 200), scale=7.0, pose=gl.POSES['arms_up'])),
             ('сгибы, 3/4 справа', dict(yaw=-0.9, center=(0, 0, 150), scale=4.0, pose=gl.POSES['bend']))]
    print(gh.views_sheet(gl.ORIG, built, SHEET, 'Гребень и талисманы вместе: до / после; кадры отражены — как в игре',
                         views, cols=4))
