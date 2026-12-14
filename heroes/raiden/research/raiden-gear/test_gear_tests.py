import hashlib
import itertools
import json
import os

import numpy as np
import pytest
from PIL import Image

import gear_lib as gl
import gear_ofuda3 as g3
import gear_pads as gp
import gear_tests as gt
import mkx_texture
import skinpatch
from mkx_package import Package

SET = ('pads', 'bracers', 'shins', 'belt', 'ofuda', 'scorch')
TITLES = {
    'pads': 'наплечники',
    'bracers': 'наручи',
    'shins': 'поножи',
    'belt': 'пояс-жгут и бумажные молнии',
    'ofuda': 'талисманы на шляпе',
    'scorch': 'шляпа, опалённая молниями',
    'all': 'весь набор',
}
MESH_KEYS = ('P', 'T', 'SK', 'UV', 'PM', 'tris', 'adj')
# пакеты пункта: имя файла -> (оригинал, разрешённые объекты, меши)
PACKAGES = {gl.CHAR: (gl.ORIG, gl.ALLOWED, (gl.BODY, gl.HAT)),
            gl.SCRIPT: (gl.SCRIPT_ORIG, g3.ALLOWED, (g3.HAT,)),
            gl.UI: (gl.UI_ORIG, g3.ALLOWED, (g3.HAT,))}


def _read(path):
    with open(path, 'rb') as f:
        return f.read()


def _sha(data):
    return hashlib.sha256(data).hexdigest()


@pytest.fixture(scope='module')
def root(tmp_path_factory):
    return str(tmp_path_factory.mktemp('gear-tests'))


def _shared_masks():
    if not os.path.isdir(gl.MASKS):
        return {}
    return {f: _sha(_read(os.path.join(gl.MASKS, f))) for f in sorted(os.listdir(gl.MASKS))}


@pytest.fixture(scope='module')
def shared_masks():
    """Общие маски build/masks/ до сборок этого модуля."""
    return _shared_masks()


@pytest.fixture(scope='module')
def items(root, shared_masks):
    """Все пункты собраны один раз: ключ -> папка пункта."""
    return {key: gt.build_item(key, root=root) for key in gt.ITEMS}


@pytest.fixture(scope='module')
def reverse_all(root, items):
    layers = list(reversed(gt.ITEMS['all'][1]))
    return gt.build_layers(layers, os.path.join(root, 'reverse'), gl.ORIG)


def test_items_and_titles():
    assert list(gt.ITEMS) == list(SET) + ['all']
    assert {k: v[0] for k, v in gt.ITEMS.items()} == TITLES
    for key in SET:
        assert [name for name, _ in gt.ITEMS[key][1]] == [key]
    assert [name for name, _ in gt.ITEMS['all'][1]] == list(SET)
    assert [fn for _, fn in gt.ITEMS['all'][1]] == [gt.ITEMS[k][1][0][1] for k in SET]


def test_crest_and_probes_dropped():
    """Гребень заменён опалённой шляпой, пробы запасного слоя сняты: ни пунктом, ни слоем «all»."""
    for key in ('crest', 'wraps-alt', 'crest-metal'):
        assert key not in gt.ITEMS
    layers = [name for _, ls in gt.ITEMS.values() for name, _ in ls]
    assert not [n for n in layers if 'crest' in n or n.endswith('-alt')]


def test_prune_menu(tmp_path):
    menu = tmp_path / 'menu'
    for d in ('raiden-gear-crest', 'raiden-gear-wraps-alt', 'raiden-gear-scorch', 'raiden-gear-all', 'other-skin'):
        (menu / d).mkdir(parents=True)
        (menu / d / 'skin.json').write_text('{}')
    gone = gt.prune_menu(str(tmp_path))
    assert sorted(os.path.basename(p) for p in gone) == ['raiden-gear-crest', 'raiden-gear-scorch',
                                                         'raiden-gear-wraps-alt']
    assert sorted(os.listdir(menu)) == ['other-skin', 'raiden-gear-all']
    assert gt.prune_menu(str(tmp_path / 'nowhere')) == []


def test_delivered_menu_exact():
    """Сданное build/menu/: только весь набор, без отдельных вещей и снятых пунктов."""
    menu = os.path.join(gl.BUILD, 'menu')
    if not os.path.isdir(menu):
        pytest.skip('меню не собрано')
    got = sorted(d for d in os.listdir(menu) if d.startswith(gt.ID_PREFIX))
    assert gt.MENU == ('all',)
    assert got == ['raiden-gear-all']


def test_builds_keep_shared_masks(root, items, shared_masks):
    """Сборки во временную папку кладут маски рядом со своими пакетами, а общий build/masks/ не трогают."""
    assert _shared_masks() == shared_masks
    for key in SET:
        assert os.path.exists(gt.mask_path(key, root)), key


def test_menu_folders(root, items):
    for key, path in items.items():
        assert path == os.path.join(root, 'menu', f'raiden-gear-{key}')
        steps = sorted(os.listdir(os.path.join(root, 'steps', key)))
        names = [name for name, _ in gt.ITEMS[key][1]]
        assert steps == [f'{n}-{name}' for n, name in enumerate(names, 1)]


@pytest.mark.parametrize('key', list(TITLES))
def test_skin_json_and_patch(key, root, items):
    path = items[key]
    with open(os.path.join(path, 'skin.json'), encoding='utf-8') as f:
        meta = json.load(f)
    title = f'Рейден — тест: {TITLES[key]}'
    assert meta['format'] == 1
    assert meta['id'] == f'raiden-gear-{key}'
    assert meta['title'] == title
    assert meta['hero_id'] == 'Raiden'
    assert meta['set'] == gl.SET_ID and meta['set_title'] == gl.SET_TITLE
    assert meta['palette'] == meta['id'] and meta['palette_title'] == title
    want = {gl.CHAR: gt.final_package(key, root)}
    if key in gt.SCRIPT_ITEMS:
        want[gl.SCRIPT] = gt.final_script_package(key, root)
    if key in gt.UI_ITEMS:
        want[gl.UI] = gt.final_ui_package(key, root)
    assert sorted(meta['packages']) == sorted(want)
    assert sorted(os.listdir(path)) == sorted(['skin.json'] + [p['patch'] for p in meta['packages'].values()])
    for name, built in want.items():
        pk = meta['packages'][name]
        orig = _read(PACKAGES[name][0])
        assert pk['patch'] == os.path.splitext(name)[0] + '.patch'
        assert pk['size'] == len(orig) and pk['original_sha256'] == _sha(orig)
        res = skinpatch.apply_patch(orig, _read(os.path.join(path, pk['patch'])))
        assert _sha(res) == pk['result_sha256']
        assert _read(built) == res


def test_second_package_contract(root, items):
    """build_steps('all') по-прежнему отдаёт CHAR_Raiden_B.xxx, script_package — Char_Raiden_B_ScriptAssets.xxx (их ждёт
    сборка расцветок), третий пакет — отдельной функцией ui_package; у отдельных вещей второго и третьего пакетов нет."""
    assert list(gt.SCRIPT_ITEMS) == list(gt.UI_ITEMS) == ['all']
    assert [name for name, _ in gt.SCRIPT_ITEMS['all']] == [name for name, _ in gt.UI_ITEMS['all']] == ['ofuda3']
    assert os.path.basename(gt.final_package('all', root)) == gl.CHAR
    assert os.path.basename(gt.final_script_package('all', root)) == gl.SCRIPT
    assert os.path.basename(gt.final_ui_package('all', root)) == gl.UI
    assert gt.final_ui_package('all', root) == os.path.join(root, 'ui-steps', 'all', '1-ofuda3', gl.UI)
    assert gt.script_package('pads', root) is None and gt.ui_package('pads', root) is None


def test_ui_same_item_as_in_battle(root, items):
    """Третий пакет «all» несёт ту же вещь, что второй: объекты шляпы расходятся только там, где расходятся
    оригиналы."""
    assert g3.ui_mismatches(gt.final_script_package('all', root), gt.final_ui_package('all', root)) == []


def _erode(mask, n):
    """Сжатие маски квадратом (2n+1)²: остаются точки, у которых весь квадрат вокруг — маска."""
    m = mask.copy()
    for _ in range(n):
        p = np.pad(m, 1, constant_values=False)
        out = m.copy()
        for dy, dx in itertools.product((0, 1, 2), repeat=2):
            out &= p[dy:dy + m.shape[0], dx:dx + m.shape[1]]
        m = out
    return m


def test_item_masks_disjoint(root, items):
    masks = gt.item_masks(root)
    assert list(masks) == list(SET)
    for key, m in masks.items():
        assert m.shape == (2048, 2048) and m.sum() > 10000, key
    core = {k: _erode(m, gt.BLEED_TOLERANCE) for k, m in masks.items()}
    bad = []
    for a, b in itertools.combinations(SET, 2):
        n = int(((core[a] & masks[b]) | (masks[a] & core[b])).sum())
        if n:
            bad.append(f'{a} и {b}: {n} точек')
    assert not bad, 'маски вещей пересекаются: ' + '; '.join(bad)


def test_all_package_ok(root, items):
    changed = gl.assert_package_ok(gt.final_package('all', root), gl.ORIG)
    assert changed == {gl.BODY, gl.HAT, 'Raiden_B_DIFF', 'Raiden_B_Norm', 'Raiden_B_Pmsk'}
    changed = gl.assert_package_ok(gt.final_script_package('all', root), gl.SCRIPT_ORIG, g3.ALLOWED,
                                   gl.SCRIPT_ORIG, (g3.HAT,))
    assert changed == set(g3.ALLOWED)
    changed = gl.assert_package_ok(gt.final_ui_package('all', root), gl.UI_ORIG, g3.ALLOWED, gl.UI_ORIG, (g3.HAT,))
    assert changed == set(g3.ALLOWED)


def _covered(size):
    """Точки атласа size² под треугольниками оригинала, которые рисуются: секции тела 0–4 и шляпа."""
    body, hat = gl.Edit.load(gl.ORIG, gl.BODY), gl.Edit.load(gl.ORIG, gl.HAT)
    rows = np.concatenate([gl.section_rows(body, i) for i in range(5)])
    return gl.texel_mask(body.UV[:, :2], body.tris[rows], size) | gl.texel_mask(hat.UV[:, :2], hat.tris, size)


def _diff(a, b, name, mip):
    return np.abs(np.asarray(mkx_texture.decode_mip(a, mip), int)
                  - np.asarray(mkx_texture.decode_mip(b, mip), int)).max(-1)


def test_paint_stays_off_other_items(root, items):
    """Фактическая краска каждой вещи (точки, изменённые больше шума BC7) не задевает точек чужой вещи под
    треугольниками."""
    masks = gt.item_masks(root)
    orig = Package.load(gl.ORIG)
    bad = []
    for name, size in (('Raiden_B_DIFF', 2048), ('Raiden_B_Norm', 4096)):
        cov, k = _covered(size), size // 2048
        top = mkx_texture.read_texture(orig, name).mips[0]
        paint = {key: _diff(Package.load(gt.final_package(key, root)), orig, name, top) > gt.BC7_NOISE
                 for key in SET}
        for a, b in itertools.permutations(SET, 2):
            n = int((paint[a] & cov & masks[b].repeat(k, 0).repeat(k, 1)).sum())
            if n:
                bad.append(f'{name}: краска {a} на точках {b}: {n}')
    assert not bad, '; '.join(bad)


def test_all_reverse_order_same_geometry(root, items, reverse_all):
    """«all» в обратном порядке слоёв: меши байт в байт, Pmsk тот же, на верхнем уровне DIFF и Norm все точки под
    треугольниками те же (расходится только пустое место атласа — см. следующий тест)."""
    a, b = Package.load(gt.final_package('all', root)), Package.load(reverse_all)
    gl.assert_package_ok(reverse_all, gl.ORIG)
    assert gl.changed_exports(a, b) <= {'Raiden_B_DIFF', 'Raiden_B_Norm'}
    for name in (gl.BODY, gl.HAT):
        x, y = gl.Edit.load(a, name), gl.Edit.load(b, name)
        for k in MESH_KEYS:
            assert np.array_equal(getattr(x, k), getattr(y, k)), (name, k)
    for name in ('Raiden_B_DIFF', 'Raiden_B_Norm'):
        top = mkx_texture.read_texture(a, name).mips[0]
        d = _diff(a, b, name, top)
        assert not (d > 0)[_covered(top.width)].any(), name


def _own_mask(key, root):
    """Маски всех слоёв пункта (сборка кладёт маску рядом с пакетом слоя)."""
    steps = os.path.join(root, 'steps', key)
    out = np.zeros((2048, 2048), bool)
    for d in os.listdir(steps):
        for f in os.listdir(os.path.join(steps, d)):
            if f.endswith('.png'):
                out |= np.asarray(Image.open(os.path.join(steps, d, f)).convert('L')) > 127
    return out


def _blocks(m):
    S = m.shape[0]
    return np.kron(m.reshape(S // 4, 4, S // 4, 4).any((1, 3)), np.ones((4, 4), bool))


@pytest.mark.parametrize('key', list(SET))
def test_paint_inside_own_mask(key, root, items):
    """Маска вещи — её фактическая краска (точки под треугольниками и кайма разгона). На верхнем уровне каждой
    текстуры точка, отличная от оригинала хоть на единицу, лежит в маске (для Norm 4096 — в маске, увеличенной
    вдвое) или в блоке BC7 4 × 4, который маска задевает: такой блок перекодируется целиком, и его остальные точки
    сдвигаются (при сборке — до 92 единиц у соседей резкой краски), но это шум сжатия, а не краска, и в блоки, где
    нет точек маски, он не выходит. И наоборот: маска не шире краски — почти все её точки изменены."""
    own = _own_mask(key, root)
    assert own.sum() > 10000
    orig, pkg = Package.load(gl.ORIG), Package.load(gt.final_package(key, root))
    changed = np.zeros_like(own)
    for name in gl.TEXTURES:
        top = mkx_texture.read_texture(orig, name).mips[0]
        d = _diff(pkg, orig, name, top) > 0
        k = d.shape[0] // 2048
        m = np.kron(own, np.ones((k, k), bool)) if k > 1 else own
        if key == 'pads' and name == gp.PMSK:
            m = m | _heel()      # Pmsk шва на пятках пишут наплечники, но в маске краски его нет
        out = d & ~_blocks(m)
        assert not out.any(), (name, int(out.sum()), np.argwhere(out)[:5].tolist())
        changed |= gl.pool_mask(d, 2048)
    assert changed[own].mean() > 0.99


def _heel():
    orig = gl.Edit.load(gl.ORIG, gl.BODY)
    return gp.heel_texels(orig, gp.layout(orig), gl.read_textures(gl.ORIG, [gp.PMSK])[gp.PMSK],
                          gl.Edit.load(gl.ORIG, gl.HAT))


def test_all_kimono_layer(root, items):
    """В «all» вся ткань кимоно (секция 0) вне наплечников — на слое кимоно: Pmsk.B не ниже 251 (255 и шум BC7), в том
    числе на шве на пятках. Исключение — 72 точки по краям островов кимоно со светлым B от соседних островов: их сборка
    не трогает. Вне секции 0, наплечников и шва Pmsk такой же, как в оригинале."""
    orig = gl.Edit.load(gl.ORIG, gl.BODY)
    pm0 = np.asarray(gl.read_textures(gl.ORIG, [gp.PMSK])[gp.PMSK]).astype(int)
    pm1 = np.asarray(gl.read_textures(gt.final_package('all', root), [gp.PMSK])[gp.PMSK]).astype(int)
    c = gp.LAYER_CHANNEL
    pads = gt.item_masks(root)['pads']
    heel = _heel()
    s0 = gl.texel_mask(orig.UV[:, :2], orig.tris[gl.section_rows(orig, gp.SECTION)], 2048)
    low = s0 & ~pads & (pm1[..., c] <= gp.HEEL_B_MAX)
    assert low.sum() == 72 and not (low & heel).any()
    assert np.array_equal(pm1[low], pm0[low])
    assert (pm1[heel, c] >= 253).all() and (pm0[heel, c] == 126).all()
    rest = ~_blocks(pads | heel)
    assert np.array_equal(pm1[rest], pm0[rest])


def _drawn(pkg, size):
    """Точки уровня size² под рисуемыми треугольниками собранного меша: невырожденные строки секций тела 0–4 и шляпы."""
    body, hat = gl.Edit.load(pkg, gl.BODY), gl.Edit.load(pkg, gl.HAT)
    rows = np.concatenate([gl.section_rows(body, i) for i in range(5)])

    def live(t):
        return t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]

    return gl.texel_mask(body.UV[:, :2], live(body.tris[rows]), size) | gl.texel_mask(hat.UV[:, :2], live(hat.tris), size)


def assert_same_but_order(pa, pb):
    """Пакеты одних и тех же вещей в разном порядке: меши обоих мешей и Pmsk байт в байт; Diff и Norm под рисуемыми
    треугольниками — точка в точку на верхнем уровне, на остальных — не дальше ORDER_MIP_UNITS по RGB и
    ORDER_MIP_ALPHA_UNITS по A. -> {(текстура, ширина уровня): (наибольшая разница RGB, A)} для отчёта."""
    a, b = Package.load(pa), Package.load(pb)
    assert gl.changed_exports(a, b) <= {'Raiden_B_DIFF', 'Raiden_B_Norm'}
    for name in (gl.BODY, gl.HAT):
        x, y = gl.Edit.load(a, name), gl.Edit.load(b, name)
        for k in MESH_KEYS:
            assert np.array_equal(getattr(x, k), getattr(y, k)), (name, k)
    worst = {}
    for name in ('Raiden_B_DIFF', 'Raiden_B_Norm'):
        mips = mkx_texture.read_texture(a, name).mips
        for n, mip in enumerate(mips):
            x = np.frombuffer(a.data, 'u1', mip.size, mip.offset)
            y = np.frombuffer(b.data, 'u1', mip.size, mip.offset)
            if np.array_equal(x, y):
                continue
            d = np.abs(np.asarray(mkx_texture.decode_mip(a, mip).convert('RGBA'), int)
                       - np.asarray(mkx_texture.decode_mip(b, mip).convert('RGBA'), int))[_drawn(a, mip.width)]
            rgb, alpha = (int(d[:, :3].max()), int(d[:, 3].max())) if len(d) else (0, 0)
            worst[name, mip.width] = rgb, alpha
            limits = (0, 0) if n == 0 else (gt.ORDER_MIP_UNITS, gt.ORDER_MIP_ALPHA_UNITS)
            assert rgb <= limits[0] and alpha <= limits[1], (name, mip.width, (rgb, alpha), limits)
    return worst


def test_all_reverse_order_same_textures(root, items, reverse_all):
    assert_same_but_order(gt.final_package('all', root), reverse_all)


@pytest.mark.parametrize('first, second', gt.ORDER_PAIRS)
def test_real_pair_any_order(first, second, root, items, tmp_path):
    """Настоящие соседи с общими блоками BC7 на уровнях, собранные поверх отдельных пунктов в обоих порядках."""
    fn = {key: gt.ITEMS[key][1][0][1] for key in (first, second)}
    ab = fn[second](str(tmp_path / 'ab' / gl.CHAR), gt.final_package(first, root))
    ba = fn[first](str(tmp_path / 'ba' / gl.CHAR), gt.final_package(second, root))
    assert_same_but_order(ab, ba)


def test_packages_structure(root, items, reverse_all):
    """Все собранные пакеты (каждый слой каждого пункта и «all» в обратном порядке): то, что уронит игру, а
    assert_package_ok не видит, — gl.structure_errors."""
    paths = [reverse_all] + [os.path.join(root, 'steps', key, d, gl.CHAR)
                             for key in gt.ITEMS for d in os.listdir(os.path.join(root, 'steps', key))]
    assert len(paths) == 1 + sum(len(layers) for _, layers in gt.ITEMS.values())
    bad = {p: errs for p in paths for errs in [gl.structure_errors(p)] if errs}
    script = _script_steps(root)
    assert len(script) == sum(len(layers) for layers in gt.SCRIPT_ITEMS.values())
    ui = _ui_steps(root)
    assert len(ui) == sum(len(layers) for layers in gt.UI_ITEMS.values())
    bad.update({p: errs for p in script + ui for errs in [gl.structure_errors(p, (g3.HAT,))] if errs})
    assert not bad, bad


def _script_steps(root):
    return [os.path.join(root, 'script-steps', key, d, gl.SCRIPT)
            for key in gt.SCRIPT_ITEMS for d in os.listdir(os.path.join(root, 'script-steps', key))]


def _ui_steps(root):
    return [os.path.join(root, 'ui-steps', key, d, gl.UI)
            for key in gt.UI_ITEMS for d in os.listdir(os.path.join(root, 'ui-steps', key))]


def test_startup_hash(root, items, reverse_all):
    """Каждый слой каждого пункта (отдельные вещи и «all») и «all» в обратном порядке проходят проверку игры
    при запуске: окна сжатого файла, которые она хеширует, как у оригинала."""
    paths = [reverse_all] + [os.path.join(root, 'steps', key, d, gl.CHAR)
                             for key in gt.ITEMS for d in os.listdir(os.path.join(root, 'steps', key))]
    bad = [p for p in paths if not gl.startup_hash_ok(p)]
    bad += [p for p in _script_steps(root) if not gl.startup_hash_ok(p, gl.SCRIPT_ORIG)]
    # игра хеш UI_PS при запуске не сверяет (ui_ в пути), но сборка держит его, как у остальных пакетов
    bad += [p for p in _ui_steps(root) if not gl.startup_hash_ok(p, gl.UI_ORIG)]
    assert not bad, bad


@pytest.mark.parametrize('key', gt.MENU)
def test_delivered_menu_folder(key, tmp_path):
    """Сданная папка build/menu/raiden-gear-<ключ>: skin.json и патчи дают из оригиналов целые пакеты, которые сам
    описывает skin.json, — у «all» все три: CHAR_Raiden_B, Char_Raiden_B_ScriptAssets и UI_PS_RAIDEN_SCRIPTASSETS. Каждый — того же размера, с тем
    же хешем запуска, с теми же таблицами, меняет только разрешённые объекты, меши целы. Папки нет — проверять нечего."""
    path = os.path.join(gl.BUILD, 'menu', f'raiden-gear-{key}')
    if not os.path.isdir(path):
        pytest.skip(f'{path}: пункт не собран')
    with open(os.path.join(path, 'skin.json'), encoding='utf-8') as f:
        meta = json.load(f)
    assert meta['format'] == 1 and meta['id'] == f'raiden-gear-{key}' and meta['hero_id'] == 'Raiden'
    assert meta['title'] == f'Рейден — тест: {TITLES[key]}'
    assert meta['set'] == gl.SET_ID and meta['palette'] == meta['id']
    names = [gl.CHAR] + ([gl.SCRIPT] if key in gt.SCRIPT_ITEMS else []) + ([gl.UI] if key in gt.UI_ITEMS else [])
    assert sorted(meta['packages']) == sorted(names)
    patches = [os.path.splitext(n)[0] + '.patch' for n in names]
    assert sorted(os.listdir(path)) == sorted(['skin.json'] + patches)
    for name, patch in zip(names, patches):
        orig_path, allowed, meshes = PACKAGES[name]
        pk = meta['packages'][name]
        orig = _read(orig_path)
        assert pk['patch'] == patch and pk['size'] == len(orig) and pk['original_sha256'] == _sha(orig)
        res = skinpatch.apply_patch(orig, _read(os.path.join(path, patch)))
        assert len(res) == len(orig) and _sha(res) == pk['result_sha256']
        assert gl.startup_hash_ok(res, orig_path)
        out = tmp_path / name
        out.write_bytes(res)
        changed = gl.assert_package_ok(str(out), orig_path, allowed, orig_path, meshes)
        assert changed and changed <= set(allowed)
        assert gl.structure_errors(str(out), meshes) == []


def test_unknown_key_raises(root):
    with pytest.raises(KeyError):
        gt.build_item('nope', root=root)
