import os
import shutil

import pytest

import tremor_kit as k
import druza_skins as ds
import gear_lib
import skin_kit


def test_items_go_on_in_the_order_checked_in_the_game():
    assert tuple(i.id for i in k.ITEMS) == ('druza', 'belt') + ds.LAYERS


def test_back_plates_are_never_built_without_the_shoulders():
    assert all('druza' in ids for ids in skin_kit.subsets(k.ITEMS) if 'back' in ids)


def test_step_refuses_a_spoiled_mesh(tmp_path, monkeypatch):
    def spoil(dst, src):
        mesh = gear_lib.Edit.load(src, k.MESH)
        mesh.adj[0, 3] = 0xffff
        mesh.write()
        mesh.pkg.save(dst, target_size=os.path.getsize(src))
    src, dst = os.path.join(k.BACKUP, ds.CHAR), str(tmp_path / ds.CHAR)
    monkeypatch.setattr(ds, 'layer_build', lambda item: lambda dst, src: shutil.copyfile(src, dst))
    k.step('mask', dst, src, 'default')
    monkeypatch.setattr(ds, 'layer_build', lambda item: spoil)
    with pytest.raises(ValueError, match='меш испорчен'):
        k.step('mask', dst, src, 'default')
