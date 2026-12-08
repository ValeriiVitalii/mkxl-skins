import argparse
import os

import mkx_texture
from mkx_package import Package

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_TEXTURES = ['Tremor_A1_Diff', 'Tremor_A1_Norm', 'Tremor_A1_Pmsk', 'Tremor_A1_GlowMask',
                    'Tremor_A_EyesMouth_Diff']


def main():
    ap = argparse.ArgumentParser(description='Extract Tremor textures to PNG')
    ap.add_argument('--package', default=os.path.join(HERE, 'backup', 'CHAR_Tremor_A.xxx'))
    ap.add_argument('--out', default=os.path.join(HERE, 'out'))
    ap.add_argument('--channels', action='store_true', help='also save each RGBA channel as grayscale')
    ap.add_argument('names', nargs='*', default=DEFAULT_TEXTURES)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    pkg = Package.load(args.package)
    for name in args.names:
        tex = mkx_texture.read_texture(pkg, name)
        img = mkx_texture.decode_mip(pkg, tex.mips[0])
        img.save(os.path.join(args.out, f'{name}.png'))
        if args.channels:
            for ch, band in zip('RGBA', img.split()):
                band.save(os.path.join(args.out, f'{name}.{ch}.png'))
        print(f'{name}: {tex.width}x{tex.height}, {len(tex.mips)} mips, srgb={tex.srgb}')


if __name__ == '__main__':
    main()
