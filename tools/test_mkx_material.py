import os
import struct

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


FROZEN = 'MaterialLibraries.CHAR_MaterialLibrary.EffectTextures.CHAR_Frozen_Diff'
GREY = 'MaterialLibraries.CHAR_MaterialLibrary.Textures.CHAR_Grey'


def test_import_ref_needs_the_full_path():
    p = Package.load(BACKUP)
    assert mkx_material.import_ref(p, FROZEN) < 0 and mkx_material.import_ref(p, GREY) < 0
    assert mkx_material.import_ref(p, FROZEN) != mkx_material.import_ref(p, GREY)
    with pytest.raises(KeyError):
        mkx_material.import_ref(p, 'CHAR_Frozen_Diff')


def swapped(a, b, old, new):
    """Where int32 old of package a became new in b, and whether those values cover every changed byte."""
    changed = changed_bytes(a, b)
    starts = {s for c in changed for s in range(c - 3, c + 1)
              if struct.unpack_from('<i', a.data, s)[0] == old and struct.unpack_from('<i', b.data, s)[0] == new}
    return starts, all(any(s <= c < s + 4 for s in starts) for c in changed)


def test_retarget_texture_swaps_only_the_references():
    p, orig = Package.load(BACKUP), Package.load(BACKUP)
    ice, grey = mkx_material.import_ref(p, FROZEN), mkx_material.import_ref(p, GREY)
    tails, refs = mkx_material.retarget_texture(p, ice, grey)
    assert tails > 0 and refs > 0
    starts, covered = swapped(orig, p, ice, grey)
    assert len(starts) == tails + refs and covered
    assert mkx_material.retarget_texture(p, ice, grey) == (0, 0)
    assert len(p.data) == len(orig.data)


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


RAIDEN = os.path.join(HERE, 'backup', 'CHAR_Raiden_B.xxx')
LEATHER_B = 'RA_B1_Leather_MIC'
# Equal to their defaults in every CHAR_Costume_MAT variant of Startup.xxx.
LEATHER_B_AT_DEFAULT = ['PRIMARY_DetailNormal_Blend', 'PRIMARY_Roughness', 'PRIMARY_Specularity']
TINT_TEMPLATES = ['RA_B1_Cloth2_AP_MIC', 'RA_B1_Cloth1_AP_MIC']


def element_tags(p, mic, prop):
    for name, typ, pos, size in mkx_material._tags(p, p.export(mic).offset):
        if name == prop:
            q, out = pos + 4, {}
            for _ in range(int.from_bytes(p.data[pos:pos + 4], 'little')):
                spans, q = mkx_material._tag_list(p, q)
                out[mkx_material._name(p, spans[0].value)] = [s.name for s in spans]
            return out
    return {}


def leather_params(p):
    tint = mkx_material.template_param(p, TINT_TEMPLATES, 'VectorParameterValues', 'PRIMARY_AlbedoTint',
                                       (0.12, 0.08, 0.05, 1.0))
    alt = mkx_material.template_param(p, TINT_TEMPLATES, 'VectorParameterValues', 'ALTERNATE_AlbedoTint',
                                      (0.2, 0.1, 0.3, 1.0))
    desat = mkx_material.template_param(p, TINT_TEMPLATES, 'ScalarParameterValues', 'PRIMARY_AlbedoTintDesaturate', 1.0)
    alt_desat = mkx_material.renamed_param(p, desat, 'ALTERNATE_AlbedoTintDesaturate')
    return {'PRIMARY_AlbedoTint': tint, 'ALTERNATE_AlbedoTint': alt, 'PRIMARY_AlbedoTintDesaturate': desat,
            'ALTERNATE_AlbedoTintDesaturate': alt_desat}


def test_add_params_adds_vectors_and_scalars_to_a_material_without_vectors():
    p, orig = Package.load(RAIDEN), Package.load(RAIDEN)
    e = p.export(LEATHER_B)
    mkx_material.add_params(p, LEATHER_B, leather_params(p), LEATHER_B_AT_DEFAULT)
    vec = mkx_material.vector_params(p, LEATHER_B)
    assert vec['PRIMARY_AlbedoTint'] == pytest.approx((0.12, 0.08, 0.05, 1.0))
    assert vec['ALTERNATE_AlbedoTint'] == pytest.approx((0.2, 0.1, 0.3, 1.0))
    sca, before = mkx_material.scalar_params(p, LEATHER_B), mkx_material.scalar_params(orig, LEATHER_B)
    assert sca['PRIMARY_AlbedoTintDesaturate'] == sca['ALTERNATE_AlbedoTintDesaturate'] == 1.0
    assert {k: v for k, v in sca.items() if 'Desaturate' not in k} == {
        k: v for k, v in before.items() if k not in LEATHER_B_AT_DEFAULT}
    assert tag_names(p, LEATHER_B) == ['ScalarParameterValues', 'TextureParameterValues', 'VectorParameterValues',
                                       'Parent', 'ReferencedTextures']
    assert param_elements(p, LEATHER_B, 'TextureParameterValues') == param_elements(orig, LEATHER_B, 'TextureParameterValues')
    assert mkx_material.get_object_refs(p, LEATHER_B, 'Parent') == mkx_material.get_object_refs(orig, LEATHER_B, 'Parent')
    assert set(mkx_material.get_object_refs(p, LEATHER_B, 'ReferencedTextures')) == set(
        mkx_material.get_object_refs(orig, LEATHER_B, 'ReferencedTextures'))
    assert mkx_material._tag_list(p, e.offset)[1] == e.offset + e.size
    diff = changed_bytes(p, orig)
    assert diff and e.offset <= diff[0] and diff[-1] < e.offset + e.size


def test_add_params_keeps_guids_while_there_is_room_and_drops_them_from_the_end():
    p = Package.load(RAIDEN)
    params = leather_params(p)
    # 348 bytes from three scalars: the array header and four elements fit only without their GUIDs.
    mkx_material.add_params(p, LEATHER_B, params, LEATHER_B_AT_DEFAULT)
    assert all(len(t) == 2 for t in element_tags(p, LEATHER_B, 'VectorParameterValues').values())
    q = Package.load(RAIDEN)
    tint = leather_params(q)['PRIMARY_AlbedoTint']
    mkx_material.add_params(q, 'RA_B1_Cloth1_AP_MIC', {'PRIMARY_AlbedoTint': tint},
                            ['ALTERNATE_Roughness', 'ALTERNATE_DetailNormal_Tiling'])
    assert element_tags(q, 'RA_B1_Cloth1_AP_MIC', 'VectorParameterValues')['PRIMARY_AlbedoTint'] == [
        'ParameterName', 'ParameterValue', 'ExpressionGUID']


def test_renamed_param_has_the_new_name_and_no_guid():
    p = Package.load(RAIDEN)
    desat = mkx_material.template_param(p, TINT_TEMPLATES, 'ScalarParameterValues', 'PRIMARY_AlbedoTintDesaturate', 0.5)
    alt = mkx_material.renamed_param(p, desat, 'ALTERNATE_AlbedoTintDesaturate')
    raw, at = alt.forms[0]
    assert len(alt.forms) == 1 and raw == desat.forms[1][0][:24] + raw[24:32] + desat.forms[1][0][32:]
    assert mkx_material._name(type('P', (), {'names': p.names, 'data': raw})(), 24) == 'ALTERNATE_AlbedoTintDesaturate'
    with pytest.raises(ValueError):
        mkx_material.renamed_param(p, mkx_material.NewParam(desat.tag, desat.value, [(b'\0' * 68, 52)]), 'X')


def test_add_params_reject_what_cannot_be_added():
    p = Package.load(RAIDEN)
    params = leather_params(p)
    with pytest.raises(KeyError):  # already there: set_vector_param changes it in place
        mkx_material.add_params(p, 'RA_B1_Cloth2_AP_MIC', {'PRIMARY_AlbedoTint': params['PRIMARY_AlbedoTint']}, [])
    with pytest.raises(KeyError):
        mkx_material.add_params(p, LEATHER_B, params, ['NoSuchScalar'])
    with pytest.raises(KeyError):
        mkx_material.template_param(p, TINT_TEMPLATES, 'VectorParameterValues', 'NoSuchColor', (1, 1, 1, 1))
    with pytest.raises(ValueError):  # no room: nothing dropped
        mkx_material.add_params(p, LEATHER_B, params, [])


def test_uniform_expressions_list_the_tail_in_order():
    """Костюм набора LightningPhase у Рейдена B: векторы, потом скаляры; FX_EdgeColor — четвёртый вектор."""
    p = Package.load(os.path.join(HERE, 'backup', 'CHAR_Raiden_B.xxx'))
    tail = mkx_material.uniform_expressions(p, p.exports[269])
    vectors = [u for u in tail if u.kind == 'VectorParameter']
    assert [u.param for u in vectors[:4]] == ['WOUNDS_ColorA', 'WOUNDS_ColorB', 'SelectionColor', 'FX_EdgeColor']
    assert vectors[3].value == pytest.approx((0.75, 1.25, 1.5, 0.0))
    scalars = [u.param for u in tail if u.kind == 'ScalarParameter']
    assert scalars.index('DissolveValue') == scalars.index('LightningValue') + 1
    assert {u.kind for u in tail} >= {'Time', 'Constant', 'Periodic', 'FoldedMath', 'AppendVector', 'Texture'}
    assert all(a.offset < b.offset for a, b in zip(tail, tail[1:]))
