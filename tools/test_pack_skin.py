import hashlib
import json
import os

import pytest
from PIL import Image

import inject
import pack_skin
import skinpatch

HERE = os.path.dirname(__file__)
V2_DIR = os.path.join(HERE, '..', 'heroes', 'tremor', 'skins', 'saved', 'v2-obsidian-bronze-main_option-bordo-graphite')
V2_SPEC = json.load(open(os.path.join(V2_DIR, 'skin.json')))


def test_pack_writes_skin_folder(tmp_path):
    out = tmp_path / 's'
    meta = pack_skin.pack(V2_DIR, str(out), 'tremor-blood-crystal', 'Кровавый кристалл', 'Tremor', 'Тремор',
                          preview=os.path.join(V2_DIR, 'ingame_training.jpg'),
                          preview_option=os.path.join(V2_DIR, 'preview_option.jpg'))
    assert meta['format'] == 1 and meta['id'] == 'tremor-blood-crystal' and meta['title'] == 'Кровавый кристалл'
    assert meta['hero_id'] == 'Tremor' and meta['hero_title'] == 'Тремор'
    assert set(meta['packages']) == {n + '.xxx' for n in V2_SPEC}
    for name, p in meta['packages'].items():
        orig = open(os.path.join(inject.BACKUP_DIR, name), 'rb').read()
        res = skinpatch.apply_patch(orig, (out / p['patch']).read_bytes())
        assert hashlib.sha256(orig).hexdigest() == p['original_sha256']
        assert p['size'] == len(orig) == len(res)
        assert hashlib.sha256(res).hexdigest() == p['result_sha256']
    assert json.load(open(out / 'skin.json', encoding='utf-8')) == meta
    assert 'Кровавый' in (out / 'skin.json').read_text(encoding='utf-8')
    assert max(Image.open(out / 'preview.jpg').size) <= 1024
    assert (out / 'preview_option.jpg').exists()


def write_skin(folder, spec):
    folder.mkdir()
    (folder / 'skin.json').write_text(json.dumps(spec))
    Image.new('RGB', (1600, 900), (120, 0, 0)).save(folder / 'p.jpg')
    return str(folder)


def test_pack_skips_unchanged_packages_and_refuses_an_empty_skin(tmp_path):
    skin = write_skin(tmp_path / 'in', {'TRAIT_TREMOR1_SCRIPTASSETS': {}})
    with pytest.raises(ValueError, match='ничего не меняет'):
        pack_skin.pack(skin, str(tmp_path / 'out'), 'x', 'X', 'Tremor', 'Тремор', preview=os.path.join(skin, 'p.jpg'))
    assert not (tmp_path / 'out' / 'skin.json').exists()


def test_pack_refuses_a_package_without_backup(tmp_path):
    skin = write_skin(tmp_path / 'in', {'CHAR_Nobody_A': {}})
    with pytest.raises(ValueError, match='CHAR_Nobody_A'):
        pack_skin.pack(skin, str(tmp_path / 'out'), 'x', 'X', 'Nobody', 'Никто', preview=os.path.join(skin, 'p.jpg'))
