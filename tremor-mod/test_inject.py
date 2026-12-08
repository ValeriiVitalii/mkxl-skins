import json
import os
import shutil
import struct

import pytest
from PIL import Image

import inject
import mkx_material
import mkx_particles
import mkx_texture
from mkx_package import Package

HERE = os.path.dirname(__file__)
BACKUP = os.path.join(HERE, 'backup', 'CHAR_Tremor_A.xxx')
SCRIPT_ASSETS = os.path.join(HERE, 'backup', 'Char_Tremor_A_ScriptAssets.xxx')
TRAIT3 = os.path.join(HERE, 'backup', 'TRAIT_TREMOR3_SCRIPTASSETS.xxx')
BLOOD_RULE = {'match': 'Crystal', 'hue_range': [70, 230], 'min_sat': 0.2, 'tint': [1.0, 0.02, 0.05], 'floor': 0.15}


def greens(pkg, system):
    out = []
    for t in mkx_particles.color_tables(pkg, system):
        vals = struct.unpack_from(f'<{t.count}f', pkg.data, t.offset)
        out += [vals[i:i + 3] for i in range(2, t.count, 3) if vals[i + 1] > vals[i] * 1.3 and vals[i + 1] > 0.05]
    return out


def test_build_is_repeatable(tmp_path):
    Image.new('RGBA', (512, 512), (255, 0, 0, 255)).save(tmp_path / 'glow.png')
    spec = {'textures': {'Tremor_A1_GlowMask': 'glow.png'}}
    a, b = tmp_path / 'a.xxx', tmp_path / 'b.xxx'
    inject.build(BACKUP, spec, tmp_path, a)
    inject.build(BACKUP, spec, tmp_path, b)
    assert a.read_bytes() == b.read_bytes()
    assert os.path.getsize(a) == os.path.getsize(BACKUP)
    q = Package.load(a)
    assert mkx_texture.decode_mip(q, mkx_texture.read_texture(q, 'Tremor_A1_GlowMask').mips[0]).getpixel((5, 5))[0] >= 250


def test_build_applies_material_params(tmp_path):
    out = tmp_path / 'm.xxx'
    inject.build(BACKUP, {'materials': {'TR_A1_Skin_T1_Crystal_MIC': {'GlowColor': [2.5, 0.0, 0.0, 1.0]}}}, tmp_path, out)
    got = mkx_material.vector_params(Package.load(out), 'TR_A1_Skin_T1_Crystal_MIC')['GlowColor']
    assert got == pytest.approx((2.5, 0.0, 0.0, 1.0))


def test_build_recolors_only_matching_particles(tmp_path):
    out = tmp_path / 'fx.xxx'
    inject.build(SCRIPT_ASSETS, {'particles': [BLOOD_RULE]}, tmp_path, out)
    orig, q = Package.load(SCRIPT_ASSETS), Package.load(out)
    assert greens(orig, 'TR_RockProjectile_Crystal_Burst_FX')
    assert not greens(q, 'TR_RockProjectile_Crystal_Burst_FX')
    assert not greens(q, 'TR_CrystalFists_In_FX')
    assert greens(q, 'TR_CharOnFire_Limb_FX') == greens(orig, 'TR_CharOnFire_Limb_FX')
    assert os.path.getsize(out) == os.path.getsize(SCRIPT_ASSETS)


def tables(pkg, system):
    return [struct.unpack_from(f'<{t.count}f', pkg.data, t.offset)[2:] for t in mkx_particles.color_tables(pkg, system)]


def test_build_multiplies_matching_particle_colors(tmp_path):
    out = tmp_path / 'gp.xxx'
    factor = [1.2, 0.75, 0.72]
    inject.build(SCRIPT_ASSETS, {'particles': [{'match': '^TR_GroundPound_', 'multiply': factor}]}, tmp_path, out)
    orig, q = Package.load(SCRIPT_ASSETS), Package.load(out)
    for before, after in zip(tables(orig, 'TR_GroundPound_Projectile_FX'), tables(q, 'TR_GroundPound_Projectile_FX')):
        assert after == pytest.approx([v * factor[i % 3] for i, v in enumerate(before)], abs=1e-6)
    assert tables(q, 'TR_RockPuncher_FX') == tables(orig, 'TR_RockPuncher_FX')


def test_build_repoints_object_references(tmp_path):
    out = tmp_path / 'ref.xxx'
    spec = {'references': [
        {'object': 'Tremor_Projectile_Crystal_Sk', 'property': 'Materials', 'index': 1, 'to': 'Tremor_InteractRock_MIC'},
        {'object': 'Tremor_Buzzsaw_Crystal_MIC', 'property': 'Parent', 'to': 'Tremor_InteractRock_MIC'},
    ]}
    report = inject.build(TRAIT3, spec, tmp_path, out)
    assert report == ['Tremor_Projectile_Crystal_Sk.Materials[1] -> Tremor_InteractRock_MIC',
                      'Tremor_Buzzsaw_Crystal_MIC.Parent -> Tremor_InteractRock_MIC']
    q = Package.load(out)
    rock = mkx_material.object_ref(q, 'Tremor_InteractRock_MIC')
    assert mkx_material.get_object_refs(q, 'Tremor_Projectile_Crystal_Sk', 'Materials') == [
        mkx_material.object_ref(q, 'Tremor_Projectile_Crystal_MIC'), rock]
    assert mkx_material.get_object_refs(q, 'Tremor_Buzzsaw_Crystal_MIC', 'Parent') == [rock]
    assert os.path.getsize(out) == os.path.getsize(TRAIT3)


def test_build_gives_material_its_own_colors(tmp_path):
    out = tmp_path / 'own.xxx'
    ember = {'GlowColor': [1.2, 0.04, 0.03, 1.0], 'BaseColor': [0.035, 0.025, 0.025, 1.0]}
    spec = {'references': [{'object': 'Tremor_Buzzsaw_Crystal_MIC', 'property': 'Parent', 'to': 'Tremor_Projectile_Crystal_MIC'}],
            'own_colors': {'Tremor_Buzzsaw_Crystal_MIC': {'template': 'Tremor_Projectile_Crystal_MIC', 'colors': ember}}}
    report = inject.build(TRAIT3, spec, tmp_path, out)
    assert report[-1] == 'Tremor_Buzzsaw_Crystal_MIC: own BaseColor, GlowColor'
    got = mkx_material.vector_params(Package.load(out), 'Tremor_Buzzsaw_Crystal_MIC')
    assert set(got) == set(ember)
    for k, v in ember.items():
        assert got[k] == pytest.approx(v)
    assert os.path.getsize(out) == os.path.getsize(TRAIT3)


def test_install_replaces_every_package(tmp_path):
    assets, skin, backups = tmp_path / 'Asset', tmp_path / 'skin', tmp_path / 'backup'
    for d in (assets, skin, backups):
        d.mkdir()
    for src in (BACKUP, SCRIPT_ASSETS):
        shutil.copyfile(src, backups / os.path.basename(src))
        shutil.copyfile(src, assets / os.path.basename(src))
    (skin / 'skin.json').write_text(json.dumps({
        'CHAR_Tremor_A': {'materials': {'TR_A1_Skin_T1_Crystal_MIC': {'GlowColor': [3.0, 0.0, 0.0, 1.0]}}},
        'Char_Tremor_A_ScriptAssets': {'particles': [BLOOD_RULE]},
    }))
    inject.install(skin, str(assets), str(backups))
    assert not list(assets.glob('*.tmp'))
    assert (assets / 'CHAR_Tremor_A.xxx').read_bytes() != (backups / 'CHAR_Tremor_A.xxx').read_bytes()
    assert not greens(Package.load(assets / 'Char_Tremor_A_ScriptAssets.xxx'), 'TR_CrystalFists_Out_FX')
    inject.restore(str(assets), str(backups))
    for name in ('CHAR_Tremor_A.xxx', 'Char_Tremor_A_ScriptAssets.xxx'):
        assert (assets / name).read_bytes() == (backups / name).read_bytes()


def test_install_rejects_package_without_backup(tmp_path):
    (tmp_path / 'skin.json').write_text(json.dumps({'NoSuchPackage': {}}))
    with pytest.raises(SystemExit):
        inject.install(tmp_path, str(tmp_path), str(tmp_path))


def test_build_adds_colors_a_material_lacks(tmp_path):
    out = tmp_path / 'add.xxx'
    dark = [0.3, 0.3, 0.32, 1.0]
    spec = {'materials': {'TR_A1_Leather2_AP_MIC': {'ALTERNATE_AlbedoTint': [1.1, 0.5, 0.2, 1.0]}},
            'add_colors': {'TR_A1_Leather2_AP_MIC': {
                'template': 'TR_A1_Leather1_AP_MIC', 'colors': {'PRIMARY_AlbedoTint': dark},
                'drop_scalars': ['PRIMARY_DetailNormal_Tiling', 'ALTERNATE_DetailNormal_Blend']}}}
    report = inject.build(BACKUP, spec, tmp_path, out)
    assert report[-1] == 'TR_A1_Leather2_AP_MIC: add PRIMARY_AlbedoTint'
    got = mkx_material.vector_params(Package.load(out), 'TR_A1_Leather2_AP_MIC')
    assert got['PRIMARY_AlbedoTint'] == pytest.approx(dark)
    assert got['ALTERNATE_AlbedoTint'] == pytest.approx((1.1, 0.5, 0.2, 1.0))  # set before the rebuild, kept by it
    assert os.path.getsize(out) == os.path.getsize(BACKUP)


def test_build_sets_scalar_params(tmp_path):
    out = tmp_path / 'scalars.xxx'
    spec = {'scalars': {'TR_A1_Metal_MIC': {'PRIMARY_Specularity': 1.0, 'PRIMARY_Metallic': 0.95}}}
    report = inject.build(BACKUP, spec, tmp_path, out)
    assert report == ['TR_A1_Metal_MIC: PRIMARY_Metallic, PRIMARY_Specularity']
    got = mkx_material.scalar_params(Package.load(out), 'TR_A1_Metal_MIC')
    assert got['PRIMARY_Specularity'] == pytest.approx(1.0)
    assert got['PRIMARY_Metallic'] == pytest.approx(0.95)
