import concurrent.futures
import hashlib
import json
import os

import pytest

import mkx_hvs
import skin_kit
import skinpatch
from mkx_package import Package
from skin_kit import Item, Palette, Set

BACKUP = os.path.join(os.path.dirname(__file__), 'backup')
FILE = 'TRAIT_Raiden2_ScriptAssets.xxx'     # самый маленький из пакетов игры, что лежат в backup/
ITEMS = (Item('pads', 'Наплечники', ''), Item('belt', 'Пояс', ''), Item('back', 'Щитки', '', needs=('pads',)))
SETS = (Set('set1', 'Набор', ITEMS),)
PALETTES = (Palette('default', 'Стандартная', ('#000000',) * 3), Palette('red', 'Красная', ('#ff0000',) * 3))
META = {'id': 'hero-a', 'title': 'Герой', 'hero_id': 'Hero', 'hero_title': 'Герой', 'costume': 'A',
        'costume_title': 'Основной'}


def test_subsets_keep_an_item_with_what_it_hangs_on():
    assert skin_kit.subsets(ITEMS) == [(), ('pads',), ('belt',), ('pads', 'belt'), ('pads', 'back'),
                                       ('pads', 'belt', 'back')]


def test_every_palette_goes_with_every_set_and_alone():
    two = SETS + (Set('set2', 'Второй', ITEMS[:1]),)
    keys = skin_kit.combinations(two, PALETTES)
    assert keys[0] == ('', (), 'red') and ('', (), 'default') not in keys
    assert len(keys) == len(set(keys)) == 1 + 2 * (5 + 1)
    assert ('set2', ('pads',), 'red') in keys


def test_tree_lays_items_in_order_over_the_package_without_the_last_one(tmp_path):
    def step(item, dst, src, base):
        with open(src) as f, open(dst, 'w') as g:
            g.write(f'{f.read()}+{item}')
    (tmp_path / 'orig').write_text('orig')
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        got = skin_kit.build_tree(str(tmp_path / 'gear'), 'p.xxx', ITEMS, {'a': str(tmp_path / 'orig')}, step, pool)
    assert {ids for _, ids in got} == set(skin_kit.subsets(ITEMS))
    assert all(open(path).read() == '+'.join(('orig',) + ids) for (_, ids), path in got.items())


def package(path, marks):
    """Пакет игры с правками marks в последних блоках, куда проверка при запуске не смотрит."""
    pkg = Package.load(os.path.join(BACKUP, FILE))
    for i in marks:
        end = len(pkg.data) - 200_000 * i
        pkg.data[end - 64:end] = bytes([i + 1]) * 64
    pkg.save(path, target_size=os.path.getsize(os.path.join(BACKUP, FILE)))
    return str(path)


@pytest.fixture(scope='module')
def packages(tmp_path_factory):
    """Предмет или расцветка — своя правка, сочетание — все вместе."""
    root = tmp_path_factory.mktemp('packages')
    marks = {'pads': 0, 'belt': 1, 'back': 2, 'red': 3}
    out = {}
    for key in skin_kit.combinations(SETS, PALETTES):
        _, ids, palette = key
        own = [marks[i] for i in ids] + ([marks['red']] if palette == 'red' else [])
        out[key] = package(root / f'{"-".join(ids)}-{palette}.xxx', own)
    return out


def make(out_dir, packages):
    kit = skin_kit.Kit(str(out_dir), META, SETS, PALETTES, BACKUP)
    for key, path in packages.items():
        kit.add(*key, {FILE: path})
    return kit


def test_kit_folder_gives_back_every_combination(tmp_path, packages):
    out = tmp_path / 'hero-a'
    out.mkdir()
    (out / 'stale.png').write_bytes(b'x')
    (tmp_path / 'art').mkdir()
    (tmp_path / 'art' / 'red.png').write_bytes(b'png')
    meta = make(out, packages).finish({'dolls': {'red': {'front': {'file': 'red.png', 'at': [0, 0]}}}},
                                      str(tmp_path / 'art'))
    assert meta == json.loads((out / 'skin.json').read_text(encoding='utf-8'))
    assert sorted(os.listdir(out)) == ['kit.bin', 'red.png', 'skin.json']
    assert (meta['format'], meta['id'], meta['costume']) == (2, 'hero-a', 'A')
    assert meta['sets'][0]['items'][2] == {'id': 'back', 'title': 'Щитки', 'note': '', 'needs': ['pads']}
    data = (out / 'kit.bin').read_bytes()
    pool, orig = data[:meta['pool']], open(os.path.join(BACKUP, FILE), 'rb').read()
    entry = meta['files'][FILE]
    assert entry['original_sha256'] == hashlib.sha256(orig).hexdigest() and entry['size'] == len(orig)
    assert [(b['set'], tuple(b['items']), b['palette']) for b in meta['builds']] == list(packages)
    for build, path in zip(meta['builds'], packages.values()):
        result = entry['results'][build['files'][FILE]]
        at, size = result['patch']
        res = skinpatch.apply_patch(orig, data[at:at + size], pool)
        assert res == open(path, 'rb').read() and hashlib.sha256(res).hexdigest() == result['sha256']
    # Блок каждой правки в складе один раз, сколько бы сочетаний его ни брало.
    one = len(make(tmp_path / 'one', {k: p for k, p in packages.items() if k == ('', (), 'red')}).pool.data)
    assert len(pool) < 6 * one


def test_finish_after_a_failed_one_writes_the_same_folder(tmp_path, packages):
    kit = make(tmp_path / 'kit', packages)
    with pytest.raises(FileNotFoundError):
        kit.finish({'dolls': {'red': {'front': {'file': 'absent.png'}}}}, str(tmp_path))
    meta = kit.finish()
    assert meta == make(tmp_path / 'again', packages).finish()
    assert max(sum(r['patch']) for r in meta['files'][FILE]['results']) == os.path.getsize(tmp_path / 'kit' / 'kit.bin')


def test_kit_needs_items_and_the_costume_colours():
    for sets, palettes in (((), PALETTES), ((Set('set1', 'Пустой', ()),), PALETTES), (SETS, PALETTES[1:])):
        with pytest.raises(ValueError, match='нечего показать'):
            skin_kit.Kit('kit', META, sets, palettes, BACKUP)


def test_incomplete_kit_is_not_written(tmp_path, packages):
    left = dict(packages)
    del left['set1', ('pads',), 'red']
    with pytest.raises(ValueError, match="нет 1 сочетаний .*'pads'.*'red'"):
        make(tmp_path / 'kit', left).finish()
    assert not os.path.exists(tmp_path / 'kit')


def test_kit_refuses_what_the_game_would_not_start_with(tmp_path, monkeypatch, packages):
    kit = make(tmp_path / 'kit', {})
    path = packages['', (), 'red']
    monkeypatch.setattr(mkx_hvs, 'file_hash', lambda data, n=iter(range(9)): next(n))
    with pytest.raises(ValueError, match='игра не запустится'):
        kit.add('', (), 'red', {FILE: path})
    monkeypatch.undo()
    kit = make(tmp_path / 'kit', {})
    kit._original(FILE)
    monkeypatch.setattr(skin_kit, 'tables', lambda p: b'other')
    with pytest.raises(ValueError, match='таблицы'):
        kit.add('', (), 'red', {FILE: path})


def test_kit_refuses_a_combination_the_window_could_not_tell_apart(tmp_path, packages):
    kit = make(tmp_path / 'kit', {('', (), 'red'): packages['', (), 'red']})
    with pytest.raises(ValueError, match='те же файлы'):
        kit.add('set1', ('pads',), 'red', {FILE: packages['', (), 'red']})
    with pytest.raises(ValueError, match='ничего не меняет'):
        kit.add('set1', ('pads',), 'default', {FILE: os.path.join(BACKUP, FILE)})
