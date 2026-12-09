"""Install a skin into the game: heroes/<hero>/skins/<name>/skin.json lists the edits per game package.

{"<Package>": {"textures": {"<Texture2D>": "<file>.png"},
               "materials": {"<MIC>": {"<vector param>": [r, g, b, a]}},
               "scalars": {"<MIC>": {"<scalar param>": value}},
               "particles": [{"match": "<regex on ParticleSystem names>", "hue_range": [lo, hi],
                              "min_sat": s, "tint": [r, g, b], "floor": f},
                             {"match": "<regex>", "multiply": [r, g, b]}],
               "references": [{"object": "<export>", "property": "<name>", "index": i, "to": "<export>"}],
               "own_colors": {"<MIC>": {"template": "<MIC>", "colors": {"<vector param>": [r, g, b, a]}}},
               "add_colors": {"<MIC>": {"template": "<MIC>", "colors": {"<vector param>": [r, g, b, a]},
                                        "drop_scalars": ["<scalar param at the parent's default>"]}}}}

references re-point an object property (or element i of an object array) at another export of the same
package: the way to give an object a different material when its own color is compiled into a shader.
Shader code itself must stay untouched: the game refuses to start with an edited shader cache.
own_colors gives a MIC that has no color parameters its own (see mkx_material.own_vector_params); they run
after references, so a new parent is already in place. add_colors gives a MIC vector parameters it lacks, even
one with none at all, and keeps the rest (see mkx_material.add_vector_params).
"""
import argparse
import glob
import json
import os
import re
import shutil
import subprocess

from PIL import Image

import mkx_material
import mkx_particles
import mkx_texture
from mkx_package import Package

HERE = os.path.dirname(os.path.abspath(__file__))
BACKUP_DIR = os.path.join(HERE, 'backup')
GAME_ASSETS = os.path.expanduser(
    '~/Library/Application Support/PixelPort/GameData/prefixes/free-steam/drive_c/'
    'Program Files (x86)/Steam/steamapps/common/MK10/Asset')


def game_running():
    return subprocess.run(['pgrep', '-f', 'MK10.exe'], capture_output=True).returncode == 0


def apply(pkg, spec, skin_dir):
    report = []
    for tex, png in spec.get('textures', {}).items():
        mkx_texture.replace_texture(pkg, tex, Image.open(os.path.join(skin_dir, png)))
        report.append(tex)
    for mic, values in spec.get('materials', {}).items():
        for param, rgba in values.items():
            mkx_material.set_vector_param(pkg, mic, param, rgba)
        report.append(mic)
    for mic, values in spec.get('scalars', {}).items():
        for param, value in values.items():
            mkx_material.set_scalar_param(pkg, mic, param, value)
        report.append(f'{mic}: {", ".join(sorted(values))}')
    for rule in spec.get('particles', []):
        pattern = re.compile(rule['match'])
        systems = sorted({e.name for e in pkg.exports if e.class_name == 'ParticleSystem' and pattern.search(e.name)})
        if 'multiply' in rule:
            fn = lambda c: tuple(v * f for v, f in zip(c, rule['multiply']))
        else:
            fn = lambda c: mkx_particles.retint(c, rule['hue_range'], rule['min_sat'], rule['tint'], rule['floor'])
        changed = sum(mkx_particles.recolor_system(pkg, s, fn) for s in systems)
        report.append(f'{len(systems)} particle systems /{rule["match"]}/ ({changed} colors)')
    for ref in spec.get('references', []):
        mkx_material.set_object_ref(pkg, ref['object'], ref['property'], ref['to'], ref.get('index', 0))
        slot = f'[{ref["index"]}]' if 'index' in ref else ''
        report.append(f'{ref["object"]}.{ref["property"]}{slot} -> {ref["to"]}')
    for mic, rule in spec.get('own_colors', {}).items():
        mkx_material.own_vector_params(pkg, mic, rule['colors'], rule['template'])
        report.append(f'{mic}: own {", ".join(sorted(rule["colors"]))}')
    for mic, rule in spec.get('add_colors', {}).items():
        mkx_material.add_vector_params(pkg, mic, rule['colors'], rule['template'], rule['drop_scalars'])
        report.append(f'{mic}: add {", ".join(sorted(rule["colors"]))}')
    return report


def build(backup_path, spec, skin_dir, out_path):
    # Always start from the pristine backup so repeated runs never stack edits.
    pkg = Package.load(backup_path)
    report = apply(pkg, spec, skin_dir)
    pkg.save(out_path, target_size=os.path.getsize(backup_path))
    return report


def install(skin_dir, asset_dir=GAME_ASSETS, backup_dir=BACKUP_DIR):
    skin = json.load(open(os.path.join(skin_dir, 'skin.json')))
    missing = [p for p in skin if not os.path.exists(os.path.join(backup_dir, p + '.xxx'))]
    if missing:
        raise SystemExit(f'No backup for {", ".join(missing)}: copy the original files to {backup_dir} first.')
    # Build every package before touching the game, so a failure never leaves a half-installed skin.
    built = []
    try:
        for name, spec in skin.items():
            tmp = os.path.join(asset_dir, name + '.xxx.tmp')
            report = build(os.path.join(backup_dir, name + '.xxx'), spec, skin_dir, tmp)
            built.append((tmp, os.path.join(asset_dir, name + '.xxx'), name, report))
    except BaseException:
        for tmp, *_ in built:
            os.remove(tmp)
        raise
    for tmp, target, name, report in built:
        os.replace(tmp, target)
        print(f'{name}: {", ".join(report) or "unchanged"}')


def restore(asset_dir=GAME_ASSETS, backup_dir=BACKUP_DIR):
    for src in sorted(glob.glob(os.path.join(backup_dir, '*.xxx'))):
        shutil.copyfile(src, os.path.join(asset_dir, os.path.basename(src)))
        print('restored', os.path.basename(src))


def main():
    ap = argparse.ArgumentParser(description='Install a Tremor skin into Mortal Kombat XL')
    ap.add_argument('skin', nargs='?', help='skin folder with skin.json')
    ap.add_argument('--restore', action='store_true', help='put every original file back')
    args = ap.parse_args()
    if game_running():
        raise SystemExit('Mortal Kombat XL is running: close the game first.')
    if args.restore:
        restore()
    elif args.skin:
        install(args.skin)
    else:
        ap.error('give a skin folder or --restore')


if __name__ == '__main__':
    main()
