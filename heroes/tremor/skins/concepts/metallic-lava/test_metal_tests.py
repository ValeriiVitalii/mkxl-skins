import hashlib
import json
import os

import pytest

import metal_tests as mt
import druza_skins
import mkx_material
import skinpatch
from mkx_package import Package

KEYS = list(mt.TESTS)


def _read(path):
    with open(path, 'rb') as f:
        return f.read()


def _meta(folder):
    with open(os.path.join(folder, 'skin.json'), encoding='utf-8') as f:
        return json.load(f)


@pytest.fixture(scope='module')
def built(tmp_path_factory):
    out = str(tmp_path_factory.mktemp('metal'))
    return out, {key: mt.build(key, title, params, out=out) for key, (title, params) in mt.TESTS.items()}


@pytest.fixture(scope='module')
def base(tmp_path_factory):
    meta = _meta(os.path.join(mt.MENU, mt.BASE_ID))
    path = tmp_path_factory.mktemp('base') / druza_skins.CHAR
    path.write_bytes(druza_skins.skin_file(mt.MENU, meta, druza_skins.CHAR))
    return meta, Package.load(str(path))


@pytest.mark.parametrize('key', KEYS)
def test_patch_gives_same_size_file(built, key):
    _, menus = built
    meta = _meta(menus[key])
    e = meta['packages'][druza_skins.CHAR]
    orig = _read(os.path.join(druza_skins.ROOT, 'backup', druza_skins.CHAR))
    res = skinpatch.apply_patch(orig, _read(os.path.join(menus[key], e['patch'])))
    assert len(res) == len(orig) == e['size']
    assert hashlib.sha256(res).hexdigest() == e['result_sha256']
    assert '-test-' in meta['id'] and meta['set'] == druza_skins.SET_ID and meta['palette'] == f'test-{key}'


@pytest.mark.parametrize('key', KEYS)
def test_only_molten_material_changes(built, base, key):
    out, _ = built
    old = base[1]
    new = Package.load(os.path.join(out, key, druza_skins.CHAR))
    a, b = bytes(old.data), bytes(new.data)
    molten = new.export(mt.MOLTEN)
    lo, hi = molten.offset, molten.offset + molten.size
    assert len(a) == len(b) and a[:lo] == b[:lo] and a[hi:] == b[hi:]
    want = dict(mkx_material.vector_params(old, mt.MOLTEN))
    want.update(mt.TESTS[key][1])
    got = mkx_material.vector_params(new, mt.MOLTEN)
    assert got.keys() == want.keys()
    for k in want:
        assert got[k] == pytest.approx(want[k]), k


@pytest.mark.parametrize('key', KEYS)
def test_other_packages_are_the_base_patches(built, base, key):
    _, menus = built
    for file, e in base[0]['packages'].items():
        if file != druza_skins.CHAR:
            assert _meta(menus[key])['packages'][file] == e
            assert _read(os.path.join(menus[key], e['patch'])) == _read(os.path.join(mt.MENU, mt.BASE_ID, e['patch']))
