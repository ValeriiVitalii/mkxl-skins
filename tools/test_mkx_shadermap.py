import os

import pytest

import mkx_shadermap as sm
from mkx_package import Package

HERE = os.path.dirname(__file__)
RAIDEN = {x: os.path.join(HERE, 'backup', f'CHAR_Raiden_{x}.xxx') for x in 'ABCI'}
TREMOR_TRAIT3 = os.path.join(HERE, 'backup', 'TRAIT_TREMOR3_SCRIPTASSETS.xxx')
# Пиксельный шейдер костюма в наборе LightningPhase у Рейдена B: его хеш 3DMigoto — имя файла в моде RedLightning.
LP_COSTUME_FNV, LP_COSTUME_AT = 0x710a3209710fdd0d, 1471752


@pytest.fixture(scope='module')
def raiden_b():
    pkg = Package.load(RAIDEN['B'])
    return pkg, sm.shader_maps(pkg)


def test_every_material_owns_its_maps_by_guid(raiden_b):
    pkg, maps = raiden_b
    materials = {i + 1 for i, e in enumerate(pkg.exports) if e.class_name == 'Material'}
    owned = [m for m in maps if m.owner]
    assert {m.owner for m in owned} == materials and len(materials) == 38
    for m in owned:
        assert pkg.exports[m.owner - 1].name == m.material  # имя строкой в карте — имя экспорта с этим GUID
        assert m.shaders
    # Карты без владельца — общие материалы (рентген, культи), их экспорты в других пакетах.
    assert {m.material for m in maps if not m.owner} >= {'Male_Xray_RA_Skeleton_MAT', 'CHAR_Stump_MAT'}


def test_same_named_materials_of_different_sets_are_told_apart(raiden_b):
    pkg, maps = raiden_b
    costume = [m for m in maps if m.material == 'CHAR_Costume_MAT']
    sets = {pkg.object_path(m.owner).split('.')[-2] for m in costume}
    assert sets == {'BaseMaterials_LightningPhase', 'BaseMaterials_TraitWipe', 'BaseMaterials_Wipe',
                    'BaseMaterials_WipeEX'}
    wipe = sm.set_guids(pkg, maps, 'BaseMaterials_TraitWipe')
    assert len(wipe) == 8 and len(sm.pixel_shaders(maps, wipe)) == 28


def test_fnv_names_the_mod_shader(raiden_b):
    pkg, maps = raiden_b
    found = [(m, kind, b) for m in maps for kind, b in m.shaders if b.offset == LP_COSTUME_AT]
    assert found
    m, kind, b = found[0]
    assert sm.fnv1_64(bytes(pkg.data[b.offset:b.offset + b.size])) == LP_COSTUME_FNV
    assert kind.startswith('TNoxPixelShader') and pkg.object_path(m.owner).endswith(
        'BaseMaterials_LightningPhase.CHAR_Costume_MAT')


def test_copies_of_another_packages_objects_keep_its_path(raiden_b):
    pkg, maps = raiden_b
    lp = next(m for m in maps if m.owner and m.material == 'CHAR_Costume_MAT'
              and 'LightningPhase' in pkg.object_path(m.owner))
    assert pkg.object_path(lp.owner) == 'Characters.CHAR.Raiden.CHAR_Raiden_A.BaseMaterials_LightningPhase.CHAR_Costume_MAT'
    own = Package.load(RAIDEN['A'])
    assert any(own.object_path(m.owner) == 'BaseMaterials_LightningPhase.CHAR_Costume_MAT'
               for m in sm.shader_maps(own) if m.guid == lp.guid)


def test_copies_finds_every_costume_package_holding_the_maps(raiden_b):
    pkg, maps = raiden_b
    guids = {m.guid for m in maps if m.owner}
    paths = [RAIDEN['A'], RAIDEN['C'], RAIDEN['I'], TREMOR_TRAIT3, __file__]
    assert dict(sm.copies(guids, paths)) == {RAIDEN[x]: 38 for x in 'ACI'}


def test_cli_answers_whose_shader_a_mod_hash_is(capsys):
    sm.main([RAIDEN['B'], '--fnv', f'{LP_COSTUME_FNV:016x}'])
    out = capsys.readouterr().out
    assert f'{LP_COSTUME_FNV:016x} SeekFreeShaderCache_0 @{LP_COSTUME_AT:#x}' in out
    assert 'CHAR_Raiden_A.BaseMaterials_LightningPhase.CHAR_Costume_MAT' in out


def test_cli_lists_a_material_with_its_uniforms_and_disassembles_a_shader(capsys):
    sm.main([RAIDEN['B'], '--material', 'BaseMaterials_LightningPhase.CHAR_Costume_MAT'])
    out = capsys.readouterr().out
    assert f'@{LP_COSTUME_AT:#x}' in out and f'fnv {LP_COSTUME_FNV:016x}' in out
    assert 'VectorParameter            FX_EdgeColor' in out and 'ScalarParameter            LightningValue' in out
    sm.main([RAIDEN['B'], '--dis', hex(LP_COSTUME_AT)])
    code = capsys.readouterr().out.splitlines()
    assert 'mad r1.xyz, cb0[141].xyzx, r1.xxxx, cb0[140].xyzx' in code and code[-1] == 'ret'
