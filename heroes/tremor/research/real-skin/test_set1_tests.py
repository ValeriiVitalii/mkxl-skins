import json
import os
import shutil

import pytest

import druza_skins
import set1_tests
from druza_testlib import BACKUP


TAIL = os.path.getsize(BACKUP) - 4096


def _layer(offset, value, log):
    def build(out, base):
        log.append((os.path.basename(os.path.dirname(out)), base))
        os.makedirs(os.path.dirname(out), exist_ok=True)
        shutil.copyfile(base, out)
        with open(out, 'r+b') as f:
            f.seek(offset)
            f.write(bytes([value]))
        return out
    return build


@pytest.fixture
def item(tmp_path):
    log = []
    # правятся нули в хвосте файла: упаковка читает пакет и отказывает, если задеты его сводка или таблицы
    layers = [('one', _layer(TAIL + 1000, 7, log)), ('two', _layer(TAIL + 2000, 9, log))]
    menu = set1_tests.build_item('demo', 'проба', layers, root=str(tmp_path), base=BACKUP)
    return tmp_path, menu, log


def test_item_chains_layers_in_order(item):
    root, _, log = item
    assert [name for name, _ in log] == ['1-one', '2-two']
    assert log[0][1] == BACKUP and log[1][1] == str(root / 'demo' / '1-one' / druza_skins.CHAR)
    with open(root / 'demo' / druza_skins.CHAR, 'rb') as f:
        data = f.read()
    assert data[TAIL + 1000] == 7 and data[TAIL + 2000] == 9 and len(data) == os.path.getsize(BACKUP)


def test_item_menu_folder(item):
    root, menu, _ = item
    assert menu == str(root / 'menu' / 'tremor-set1-test-demo')
    with open(os.path.join(menu, 'skin.json'), encoding='utf-8') as f:
        meta = json.load(f)
    assert meta['id'] == 'tremor-set1-test-demo' and meta['title'] == 'Набор 1 — тест: проба'
    assert (meta['set'], meta['palette'], meta['palette_title']) == ('set1', 'test-demo', 'Тест: проба')
    assert list(meta['packages']) == [druza_skins.CHAR]
    with open(root / 'demo' / druza_skins.CHAR, 'rb') as f:
        assert meta['packages'][druza_skins.CHAR]['result_sha256'] == druza_skins._sha(f.read())
    assert os.path.isfile(os.path.join(menu, meta['packages'][druza_skins.CHAR]['patch']))


def test_test_items_stay_out_of_shipped_menu():
    # build/druza-skins/menu целиком уходит в установщик и архив; тестовым пунктам там не место
    shipped = os.path.join(druza_skins.BUILD, 'menu')
    assert not os.path.commonpath([shipped, set1_tests.TESTS]) == shipped
    assert all('-test-' in set1_tests.item_id(k) for k in set1_tests.ITEMS)


def test_stone_item_puts_arms_last():
    # предплечья красят каменный прямоугольник, из которого остальные вещи берут камень
    assert set1_tests.ITEMS['stone'][1] == ('mask', 'back', 'arms')


def test_glow_stays_out_of_stone_item():
    # свечение меняет материал металла и в игре может не загрузиться — каменные вещи от него зависеть не должны
    assert all('glow' not in k for k in set1_tests.ITEMS['stone'][1])
    assert set1_tests.ITEMS['glow-b'][1] == ('glow-b',)
    # вариант 1 правит таблицу импортов: игра с таким пакетом не запускается, в игру его не ставим
    assert 'glow' not in set1_tests.ITEMS


def test_layer_build_found_in_either_module():
    # у одних вещей сборка в build_set1_<ключ>.py, у других — прямо в set1_<ключ>.py
    import build_set1_mask
    import set1_back
    assert set1_tests.layer_build('mask') is build_set1_mask.build
    assert set1_tests.layer_build('back') is set1_back.build


def test_second_glow_variant_has_own_build():
    import set1_glow
    assert set1_tests.layer_build('glow') is set1_glow.build
    assert set1_tests.layer_build('glow-b') is set1_glow.build_b
