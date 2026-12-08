import os

import numpy as np
import pytest

import mkx_material
from mkx_package import Package

HERE = os.path.dirname(__file__)
BACKUP = os.path.join(HERE, 'backup', 'CHAR_Tremor_A.xxx')
CRYSTAL = 'TR_A1_Skin_T1_Crystal_MIC'


def test_read_vector_params():
    p = Package.load(BACKUP)
    params = mkx_material.vector_params(p, CRYSTAL)
    assert params['BaseColor'] == pytest.approx((0.2, 0.5, 0.4, 1.0))
    assert params['GlowColor'] == pytest.approx((0.0, 1.0, 2.0, 1.0))
    assert params['BaseColor_Alt'] == pytest.approx((0.0, 10.0, 7.5, 1.0))


def test_set_vector_param_roundtrip(tmp_path):
    p = Package.load(BACKUP)
    before = len(p.data)
    mkx_material.set_vector_param(p, CRYSTAL, 'GlowColor', (2.0, 0.1, 0.05, 1.0))
    assert len(p.data) == before
    out = tmp_path / 'mat.xxx'
    p.save(out, target_size=os.path.getsize(BACKUP))
    q = Package.load(out)
    assert mkx_material.vector_params(q, CRYSTAL)['GlowColor'] == pytest.approx((2.0, 0.1, 0.05, 1.0))
    assert mkx_material.vector_params(q, CRYSTAL)['BaseColor'] == pytest.approx((0.2, 0.5, 0.4, 1.0))


def test_unknown_param_raises():
    p = Package.load(BACKUP)
    with pytest.raises(KeyError):
        mkx_material.set_vector_param(p, CRYSTAL, 'NoSuchColor', (1, 1, 1, 1))


SCRIPT_ASSETS = os.path.join(HERE, 'backup', 'Char_Tremor_A_ScriptAssets.xxx')


def ref(p, name):
    return mkx_material.object_ref(p, name)


def changed_bytes(a, b):
    return np.flatnonzero(np.frombuffer(a.data, np.uint8) != np.frombuffer(b.data, np.uint8)).tolist()


def test_set_object_ref_in_array_and_property():
    p, orig = Package.load(SCRIPT_ASSETS), Package.load(SCRIPT_ASSETS)
    mkx_material.set_object_ref(p, 'Tremor_Projectile_Crystal_Sk', 'Materials', 'Tremor_CrystalRock_MIC', index=1)
    mkx_material.set_object_ref(p, 'Tremor_Buzzsaw_Crystal_MIC', 'Parent', 'Tremor_CrystalRock_MIC')
    assert mkx_material.get_object_refs(p, 'Tremor_Projectile_Crystal_Sk', 'Materials') == [
        ref(p, 'Tremor_Projectile_Crystal_MIC'), ref(p, 'Tremor_CrystalRock_MIC')]
    assert mkx_material.get_object_refs(p, 'Tremor_Buzzsaw_Crystal_MIC', 'Parent') == [ref(p, 'Tremor_CrystalRock_MIC')]
    assert len(changed_bytes(p, orig)) <= 8  # two int32 references, nothing else


def test_set_object_ref_rejects_bad_targets():
    p = Package.load(SCRIPT_ASSETS)
    with pytest.raises(KeyError):
        mkx_material.set_object_ref(p, 'Tremor_Projectile_Crystal_Sk', 'NoSuchProperty', 'Tremor_CrystalRock_MIC')
    with pytest.raises(IndexError):
        mkx_material.set_object_ref(p, 'Tremor_Projectile_Crystal_Sk', 'Materials', 'Tremor_CrystalRock_MIC', index=2)
    with pytest.raises(KeyError):
        mkx_material.set_object_ref(p, 'Tremor_Buzzsaw_Crystal_MIC', 'Parent', 'NoSuchObject')


TRAIT3 = os.path.join(HERE, 'backup', 'TRAIT_TREMOR3_SCRIPTASSETS.xxx')
SPIKES, BODY = 'Tremor_Buzzsaw_Crystal_MIC', 'Tremor_Projectile_Crystal_MIC'
EMBER = {'GlowColor': (1.2, 0.04, 0.03, 1.0), 'BaseColor': (0.035, 0.025, 0.025, 1.0)}


def vector_elements(p, mic):
    """Tag names of each VectorParameterValues element."""
    for name, typ, pos, size in mkx_material._tags(p, p.export(mic).offset):
        if name == 'VectorParameterValues':
            q, out = pos + 4, []
            for _ in range(int.from_bytes(p.data[pos:pos + 4], 'little')):
                spans, q = mkx_material._tag_list(p, q)
                out.append([s.name for s in spans])
            return out
    return []


@pytest.mark.parametrize('path', [SCRIPT_ASSETS, TRAIT3])
def test_own_vector_params_rebuild_the_export_in_place(path):
    p, orig = Package.load(path), Package.load(path)
    e = p.export(SPIKES)
    mkx_material.own_vector_params(p, SPIKES, EMBER, template=BODY)
    got = mkx_material.vector_params(p, SPIKES)
    assert set(got) == set(EMBER)
    for k, v in EMBER.items():
        assert got[k] == pytest.approx(v)
    diff = changed_bytes(p, orig)
    assert diff and e.offset <= diff[0] and diff[-1] < e.offset + e.size
    spans, end = mkx_material._tag_list(p, e.offset)
    assert end == e.offset + e.size
    assert [s.name for s in spans] == ['VectorParameterValues', 'Parent', 'ReferencedTextures']
    assert mkx_material.get_object_refs(p, SPIKES, 'Parent') == mkx_material.get_object_refs(orig, SPIKES, 'Parent')
    assert set(mkx_material.get_object_refs(p, SPIKES, 'ReferencedTextures')) == set(
        mkx_material.get_object_refs(p, BODY, 'ReferencedTextures'))
    # Whole elements as long as they fit; only the last one gives up its GUID here.
    assert vector_elements(p, SPIKES) == [['ParameterName', 'ParameterValue', 'ExpressionGUID'],
                                          ['ParameterName', 'ParameterValue']]


def test_own_vector_params_reject_what_cannot_fit_or_is_unknown():
    p = Package.load(SCRIPT_ASSETS)
    every = mkx_material.vector_params(p, BODY)
    with pytest.raises(ValueError):
        mkx_material.own_vector_params(p, SPIKES, every, template=BODY)
    with pytest.raises(KeyError):
        mkx_material.own_vector_params(p, SPIKES, {'NoSuchColor': (1, 0, 0, 1)}, template=BODY)


LEATHER2, LEATHER1 = 'TR_A1_Leather2_AP_MIC', 'TR_A1_Leather1_AP_MIC'
# Both equal the defaults of every CHAR_Costume_MAT variant in Startup.xxx, so the material looks the same without them.
AT_DEFAULT = ['PRIMARY_DetailNormal_Tiling', 'ALTERNATE_DetailNormal_Blend']
DARK = {'PRIMARY_AlbedoTint': (0.3, 0.3, 0.32, 1.0)}


def param_elements(p, mic, prop):
    """name -> raw bytes of each element of a parameter array, in order."""
    for name, typ, pos, size in mkx_material._tags(p, p.export(mic).offset):
        if name == prop:
            q, out = pos + 4, {}
            for _ in range(int.from_bytes(p.data[pos:pos + 4], 'little')):
                spans, end = mkx_material._tag_list(p, q)
                out[mkx_material._name(p, next(s.value for s in spans if s.name == 'ParameterName'))] = bytes(p.data[q:end])
                q = end
            return out
    return {}


def test_add_vector_params_make_room_from_scalars_at_default():
    p, orig = Package.load(BACKUP), Package.load(BACKUP)
    e = p.export(LEATHER2)
    mkx_material.add_vector_params(p, LEATHER2, DARK, template=LEATHER1, drop_scalars=AT_DEFAULT)
    got = mkx_material.vector_params(p, LEATHER2)
    assert got['PRIMARY_AlbedoTint'] == pytest.approx(DARK['PRIMARY_AlbedoTint'])
    assert got['ALTERNATE_AlbedoTint'] == mkx_material.vector_params(orig, LEATHER2)['ALTERNATE_AlbedoTint']
    # The new element is the template's, GUID included: only its color differs.
    new, tmpl = param_elements(p, LEATHER2, 'VectorParameterValues'), param_elements(orig, LEATHER1, 'VectorParameterValues')
    assert len(new['PRIMARY_AlbedoTint']) == len(tmpl['PRIMARY_AlbedoTint'])
    assert new['PRIMARY_AlbedoTint'][-56:] == tmpl['PRIMARY_AlbedoTint'][-56:]
    before = param_elements(orig, LEATHER2, 'ScalarParameterValues')
    assert param_elements(p, LEATHER2, 'ScalarParameterValues') == {k: v for k, v in before.items() if k not in AT_DEFAULT}
    assert mkx_material.get_object_refs(p, LEATHER2, 'Parent') == mkx_material.get_object_refs(orig, LEATHER2, 'Parent')
    assert param_elements(p, LEATHER2, 'TextureParameterValues') == param_elements(orig, LEATHER2, 'TextureParameterValues')
    assert set(mkx_material.get_object_refs(p, LEATHER2, 'ReferencedTextures')) == set(
        mkx_material.get_object_refs(orig, LEATHER2, 'ReferencedTextures'))
    spans, end = mkx_material._tag_list(p, e.offset)
    assert end == e.offset + e.size
    assert [s.name for s in spans] == [s.name for s in mkx_material._tag_list(orig, e.offset)[0]]
    diff = changed_bytes(p, orig)
    assert diff and e.offset <= diff[0] and diff[-1] < e.offset + e.size


def test_add_vector_params_reject_what_cannot_be_added():
    p = Package.load(BACKUP)
    with pytest.raises(KeyError):  # already there: set_vector_param changes it in place
        mkx_material.add_vector_params(p, LEATHER2, {'ALTERNATE_AlbedoTint': (1, 1, 1, 1)}, LEATHER1, AT_DEFAULT)
    with pytest.raises(KeyError):
        mkx_material.add_vector_params(p, LEATHER2, {'NoSuchColor': (1, 1, 1, 1)}, LEATHER1, AT_DEFAULT)
    with pytest.raises(KeyError):
        mkx_material.add_vector_params(p, LEATHER2, DARK, LEATHER1, ['NoSuchScalar'])
    with pytest.raises(ValueError):  # no room at all: even an element without its GUID takes 88 bytes
        mkx_material.add_vector_params(p, LEATHER2, DARK, LEATHER1, [])


CLOTH, CLOTH_AP = 'TR_A1_Cloth1_MIC', 'TR_A1_Cloth1_AP_MIC'
# Each equals its default in every CHAR_Costume_MAT variant of Startup.xxx.
CLOTH_AT_DEFAULT = ['PRIMARY_DetailNormal_Blend', 'PRIMARY_Metallic', 'ALTERNATE_DetailAO_Blend']
ASH = {'PRIMARY_AlbedoTint': (0.6, 0.62, 0.68, 1.0), 'ALTERNATE_AlbedoTint': (0.6, 0.62, 0.68, 1.0)}


def tag_names(p, mic):
    return [s.name for s in mkx_material._tag_list(p, p.export(mic).offset)[0]]


def test_add_vector_params_to_a_material_without_any():
    p, orig = Package.load(BACKUP), Package.load(BACKUP)
    e = p.export(CLOTH)
    mkx_material.add_vector_params(p, CLOTH, ASH, template=CLOTH_AP, drop_scalars=CLOTH_AT_DEFAULT)
    got = mkx_material.vector_params(p, CLOTH)
    assert set(got) == set(ASH)
    for k, v in ASH.items():
        assert got[k] == pytest.approx(v)
    # The array goes where the _AP_ copy keeps it: after the textures, before Parent.
    assert tag_names(p, CLOTH) == ['ScalarParameterValues', 'TextureParameterValues', 'VectorParameterValues',
                                   'Parent', 'ReferencedTextures']
    assert vector_elements(p, CLOTH) == [['ParameterName', 'ParameterValue', 'ExpressionGUID']] * 2
    before = param_elements(orig, CLOTH, 'ScalarParameterValues')
    assert param_elements(p, CLOTH, 'ScalarParameterValues') == {k: v for k, v in before.items() if k not in CLOTH_AT_DEFAULT}
    assert param_elements(p, CLOTH, 'TextureParameterValues') == param_elements(orig, CLOTH, 'TextureParameterValues')
    assert mkx_material.get_object_refs(p, CLOTH, 'Parent') == mkx_material.get_object_refs(orig, CLOTH, 'Parent')
    assert set(mkx_material.get_object_refs(p, CLOTH, 'ReferencedTextures')) == set(
        mkx_material.get_object_refs(orig, CLOTH, 'ReferencedTextures'))
    assert mkx_material._tag_list(p, e.offset)[1] == e.offset + e.size
    diff = changed_bytes(p, orig)
    assert diff and e.offset <= diff[0] and diff[-1] < e.offset + e.size


def test_add_vector_params_drop_guids_from_the_end_when_short_of_room():
    p = Package.load(BACKUP)
    two = {'PRIMARY_AlbedoTint': (0.7, 0.72, 0.78, 1.0), 'ALTERNATE_AlbedoTint': (1.11, 0.49, 0.2, 1.0)}
    # Two scalars free 232 bytes: the array header and two whole elements take 300, two without GUID 204.
    mkx_material.add_vector_params(p, 'TR_A1_Leather1_MIC', two, template=LEATHER1,
                                   drop_scalars=['PRIMARY_DetailNormal_Blend', 'PRIMARY_Metallic'])
    assert vector_elements(p, 'TR_A1_Leather1_MIC') == [['ParameterName', 'ParameterValue']] * 2
    got = mkx_material.vector_params(p, 'TR_A1_Leather1_MIC')
    for k, v in two.items():
        assert got[k] == pytest.approx(v)


METAL = 'TR_A1_Metal_MIC'


def test_set_scalar_param_in_place():
    p, orig = Package.load(BACKUP), Package.load(BACKUP)
    mkx_material.set_scalar_param(p, METAL, 'PRIMARY_Specularity', 1.0)
    got = mkx_material.scalar_params(p, METAL)
    assert got['PRIMARY_Specularity'] == 1.0
    assert got['PRIMARY_Metallic'] == pytest.approx(0.75)
    assert len(changed_bytes(p, orig)) <= 4
    with pytest.raises(KeyError):
        mkx_material.set_scalar_param(p, METAL, 'NoSuchScalar', 1.0)
