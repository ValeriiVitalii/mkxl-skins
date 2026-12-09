import numpy as np
import pytest

from druza_testlib import copy_buffers, load_original, section_rows, tetrahedron
from mkx_skelmesh import read_mesh, read_streams
from render import unpack_bones, unpack_normals
from slots import MeshEdit, fill_slot, find_slot, tangent_frames


@pytest.fixture
def edit():
    return MeshEdit.load(load_original())


def test_slot_budget(edit):
    for side in (-1, 1):
        s = find_slot(edit, side)
        assert (len(s.verts), len(s.tri_rows)) == (628, 1022)


def test_tangent_convention(edit):
    # соглашение о касательных выводится из оригинала: пересчёт должен совпасть с тем, что хранит игра
    rows = section_rows(edit, 0)
    T = tangent_frames(edit.P, edit.UV[:, :2], edit.tris[rows], unpack_normals(edit.T))
    v = np.unique(edit.tris[rows])
    tx = lambda t: (t[v, 0:3].astype('f4') - 127.5) / 127.5
    assert (np.sum(tx(T) * tx(edit.T), axis=1) > 0.7).mean() > 0.9
    assert (T[v, 7] == edit.T[v, 7]).mean() > 0.95


def test_fill_slot_roundtrip(edit):
    before = copy_buffers(edit)
    slot = find_slot(edit, -1)
    pos, nrm, tris, uv = tetrahedron()
    fill_slot(edit, slot, pos, nrm, tris, uv, uv, 'LeftShoulder')
    edit.write()
    m = read_mesh(edit.pkg, 'Tremor_A'); s = read_streams(edit.pkg, m)
    assert [(x.base_index, x.triangles) for x in m.sections] == before.sections
    assert s['count'] == before.count
    outside = np.setdiff1d(np.arange(s['count']), slot.verts)
    for key in ('positions', 'tangents', 'skin', 'point_map'):
        assert np.array_equal(s[key][outside], before.streams[key][outside])
    assert np.allclose(s['positions'][slot.verts[:12]], pos, atol=1e-4)
    t = np.array(m.indices).reshape(-1, 3)[slot.tri_rows]
    assert np.isin(t, slot.verts).all()
    assert (np.ptp(t, axis=1) == 0).sum() == 1022 - 4


def test_fill_slot_winding_matches_game(edit):
    # в игре нормаль грани по обходу смотрит внутрь (проверено на оригинале), записанные грани — так же
    slot = find_slot(edit, -1)
    pos, nrm, tris, uv = tetrahedron()
    fill_slot(edit, slot, pos, nrm, tris, uv, uv, 'LeftShoulder')
    t = edit.tris[slot.tri_rows[:4]]
    P = edit.P.astype('f8')
    face = np.cross(P[t[:, 1]] - P[t[:, 0]], P[t[:, 2]] - P[t[:, 0]])
    assert (np.sum(face * unpack_normals(edit.T)[t[:, 0]], axis=1) < 0).all()


def test_rigid_slots_single_bone(edit):            # «на что смотреть» №3
    slot = find_slot(edit, 1)
    fill_slot(edit, slot, *tetrahedron(), tetrahedron()[3], 'RightShoulder')
    ch = edit.mesh.chunks[0]
    idx, w = unpack_bones(edit.SK)                 # веса здесь уже в долях: 255 -> 1.0
    assert np.allclose(w[slot.verts].sum(1), 1) and (idx[slot.verts] < len(ch.bone_map)).all()
    rigid = slot.verts[slot.verts < ch.base_vertex + ch.rigid]
    assert len(rigid) and (w[rigid, 0] == 1).all()


def test_adjacency_stays_in_slot(edit):            # «на что смотреть» №4
    slot = find_slot(edit, -1)
    fill_slot(edit, slot, *tetrahedron(), tetrahedron()[3], 'LeftShoulder')
    assert np.isin(edit.adj[slot.tri_rows], slot.verts).all()


def test_fill_slot_point_ids_not_shared_outside(edit):
    # номера точек, которыми пользуются капюшон и ремни, не отдаются новым вершинам: иначе они «склеятся» с плитой
    slot = find_slot(edit, -1)
    fill_slot(edit, slot, *tetrahedron(), tetrahedron()[3], 'LeftShoulder')
    outside = np.setdiff1d(np.arange(len(edit.PM)), slot.verts)
    assert not np.isin(edit.PM[slot.verts[:12]], edit.PM[outside]).any()


def test_adjacency_outside_slot_avoids_slot(edit):
    # соседи капюшона и ремней ссылались на вершины пластины; после записи пластины там другое место
    slot = find_slot(edit, -1)
    fill_slot(edit, slot, *tetrahedron(), tetrahedron()[3], 'LeftShoulder')
    rows = np.setdiff1d(np.arange(len(edit.tris)), slot.tri_rows)
    assert not np.isin(edit.adj[rows], slot.verts).any()
