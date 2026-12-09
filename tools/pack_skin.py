"""Turn a skin folder (skin.json for inject.py) into a skin for the in-game switcher: patches against the
original game files plus skin.json format 1 and previews. The result goes to <game>/Skins/<id>/."""
import argparse
import hashlib
import json
import os
import tempfile

from PIL import Image

import inject
import mkx_hvs
import skinpatch

PREVIEW_SIDE = 1024


def save_preview(src, dst):
    img = Image.open(src).convert('RGB')
    img.thumbnail((PREVIEW_SIDE, PREVIEW_SIDE), Image.LANCZOS)
    img.save(dst, 'JPEG', quality=90)


def pack(skin_dir, out_dir, skin_id, title, hero_id, hero_title, preview, preview_option=None,
         backup_dir=inject.BACKUP_DIR):
    spec = json.load(open(os.path.join(skin_dir, 'skin.json'), encoding='utf-8'))
    missing = [name for name in spec if not os.path.exists(os.path.join(backup_dir, name + '.xxx'))]
    if missing:
        raise ValueError(f'no original in {backup_dir} for {", ".join(missing)}')
    patches = {}
    packages = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name, package_spec in spec.items():
            file = name + '.xxx'
            backup = os.path.join(backup_dir, file)
            built = os.path.join(tmp, file)
            inject.build(backup, package_spec, skin_dir, built)
            orig = open(backup, 'rb').read()
            res = open(built, 'rb').read()
            if res == orig:
                continue
            if len(res) != len(orig):
                raise ValueError(f'{file}: skinned package is {len(res)} bytes, the original {len(orig)}')
            mkx_hvs.check(orig, res, file)
            patch = skinpatch.make_patch(orig, res)
            if skinpatch.apply_patch(orig, patch) != res:
                raise ValueError(f'{file}: patch does not reproduce the skinned package')
            patches[name + '.patch'] = patch
            packages[file] = {
                'size': len(orig),
                'original_sha256': hashlib.sha256(orig).hexdigest(),
                'result_sha256': hashlib.sha256(res).hexdigest(),
                'patch': name + '.patch',
            }
    if not packages:
        raise ValueError('скин ничего не меняет в файлах игры')
    meta = {'format': 1, 'id': skin_id, 'title': title, 'hero_id': hero_id, 'hero_title': hero_title,
            'packages': packages}
    os.makedirs(out_dir, exist_ok=True)
    for name, patch in patches.items():
        with open(os.path.join(out_dir, name), 'wb') as f:
            f.write(patch)
    save_preview(preview, os.path.join(out_dir, 'preview.jpg'))
    if preview_option:
        save_preview(preview_option, os.path.join(out_dir, 'preview_option.jpg'))
    with open(os.path.join(out_dir, 'skin.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return meta


def main():
    ap = argparse.ArgumentParser(description='Pack a skin for the in-game skin switcher')
    ap.add_argument('skin_dir', help='folder with skin.json for inject.py')
    ap.add_argument('--id', required=True, help='folder name in Skins/, latin letters, digits and dashes')
    ap.add_argument('--title', required=True, help='name shown in the switcher')
    ap.add_argument('--hero-id', required=True, help='hero id, the same for every skin of one hero')
    ap.add_argument('--hero-title', required=True, help='hero name shown in the switcher')
    ap.add_argument('--preview', required=True, help='picture of the main colors')
    ap.add_argument('--preview-option', help='picture of the Option colors')
    ap.add_argument('--out', required=True, help='output folder, e.g. dist/Skins/<id>')
    args = ap.parse_args()
    meta = pack(args.skin_dir, args.out, args.id, args.title, args.hero_id, args.hero_title, args.preview,
                args.preview_option)
    total = sum(os.path.getsize(os.path.join(args.out, p['patch'])) for p in meta['packages'].values())
    print(f'{args.out}: {len(meta["packages"])} packages, patches {total / 2**20:.1f} MB')


if __name__ == '__main__':
    main()
