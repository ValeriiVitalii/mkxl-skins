import os

import pytest
from PIL import Image

import mkx_texture
from mkx_package import Package

HERE = os.path.dirname(__file__)
BACKUP = os.path.join(HERE, 'backup', 'CHAR_Tremor_A.xxx')


@pytest.fixture(scope='module')
def pkg():
    return Package.load(BACKUP)


def test_read_texture(pkg):
    tex = mkx_texture.read_texture(pkg, 'Tremor_A1_Diff')
    assert (tex.width, tex.height, tex.format) == (2048, 2048, mkx_texture.PF_BC7)
    assert [(m.width, m.size) for m in tex.mips][:2] == [(2048, 0x400000), (1024, 0x100000)]
    assert len(tex.mips) == 10
    assert mkx_texture.read_texture(pkg, 'Tremor_A1_Norm').width == 4096


def test_encode_decode_channel_order():
    img = Image.new('RGBA', (8, 8), (200, 40, 10, 255))
    back = mkx_texture.decode_bc7(mkx_texture.encode_bc7(img), 8, 8)
    r, g, b, a = back.getpixel((3, 3))
    assert abs(r - 200) < 6 and abs(g - 40) < 6 and abs(b - 10) < 6 and a >= 253


def test_replace_keeps_sizes(tmp_path):
    p = Package.load(BACKUP)
    before = len(p.data)
    tex = mkx_texture.read_texture(p, 'Tremor_A1_GlowMask')
    mkx_texture.replace_texture(p, 'Tremor_A1_GlowMask', Image.new('RGBA', (512, 512), (255, 0, 0, 255)))
    assert len(p.data) == before
    out = tmp_path / 'glow.xxx'
    p.save(out)
    q = Package.load(out)
    img = mkx_texture.decode_mip(q, mkx_texture.read_texture(q, 'Tremor_A1_GlowMask').mips[0])
    r, g, b, _ = img.getpixel((100, 100))
    assert r >= 250 and g <= 3 and b <= 3
    assert mkx_texture.read_texture(q, 'Tremor_A1_GlowMask').mips[-1].size == tex.mips[-1].size


def test_replace_rejects_wrong_size():
    p = Package.load(BACKUP)
    with pytest.raises(ValueError):
        mkx_texture.replace_texture(p, 'Tremor_A1_GlowMask', Image.new('RGBA', (256, 256)))


SCRIPT_ASSETS = os.path.join(HERE, 'backup', 'Char_Tremor_A_ScriptAssets.xxx')


def test_read_texture_skips_stripped_top_mips():
    p = Package.load(SCRIPT_ASSETS)
    tex = mkx_texture.read_texture(p, 'Tremor_Bullet_Refl')
    assert (tex.width, tex.height) == (512, 512)
    assert [m.width for m in tex.mips] == [128, 64, 32, 16, 8, 4]
    assert tex.mips[0].size == 16384


def test_replace_stripped_texture_from_stored_size(tmp_path):
    p = Package.load(SCRIPT_ASSETS)
    mkx_texture.replace_texture(p, 'Tremor_Bullet_Refl', Image.new('RGBA', (128, 128), (255, 0, 0, 255)))
    out = tmp_path / 'refl.xxx'
    p.save(out, target_size=os.path.getsize(SCRIPT_ASSETS))
    q = Package.load(out)
    r, g, b, _ = mkx_texture.decode_mip(q, mkx_texture.read_texture(q, 'Tremor_Bullet_Refl').mips[0]).getpixel((9, 9))
    assert r >= 250 and g <= 3 and b <= 3
