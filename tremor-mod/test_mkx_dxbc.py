import os

import pytest

import mkx_dxbc
from mkx_package import Package

HERE = os.path.dirname(__file__)
TRAIT3 = os.path.join(HERE, 'backup', 'TRAIT_TREMOR3_SCRIPTASSETS.xxx')
GREEN = (3.0, 5.0, 4.0)


@pytest.fixture(scope='module')
def original():
    return Package.load(TRAIT3)


def all_blobs(pkg):
    return [b for e in pkg.exports if e.class_name == 'ShaderCache' for b in mkx_dxbc.blobs(pkg, e)]


def colors(pkg, blob):
    return [tuple(v for v in im.values if v != 0) for im in mkx_dxbc.immediates(pkg, blob)]


def stored_checksum(pkg, blob):
    return bytes(pkg.data[blob.offset + 4:blob.offset + 20])


def test_checksum_matches_every_original_shader(original):
    shaders = all_blobs(original)
    assert len(shaders) > 100
    for b in shaders:
        assert mkx_dxbc.checksum(original.data[b.offset:b.offset + b.size]) == stored_checksum(original, b)


def test_immediates_find_the_crystal_color(original):
    with_green = [b for b in all_blobs(original) if GREEN in colors(original, b)]
    assert len(with_green) == 8
