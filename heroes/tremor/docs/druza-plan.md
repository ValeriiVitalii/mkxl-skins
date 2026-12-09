# «Друза»: пошаговый план сборки

> Документ перенесён из папки исследования `heroes/tremor/research/real-skin/`: `img/`, `build/`, `data/` и скрипты лежат там; `backup/`, `out/`, `dist/`, `switcher/` — в `tools/`; `skins/` — в `heroes/tremor/skins/`.

> **Исполнителю-агенту:** ОБЯЗАТЕЛЬНЫЙ НАВЫК: superpowers:subagent-driven-development (рекомендуется) или
> superpowers:executing-plans. Шаги отмечаются флажками (`- [ ]`).

**Цель:** собрать `build/druza/CHAR_Tremor_A.xxx` — пакет Тремора с каменными наплечниками, кристаллами и
чешуёй на руке, того же размера, что оригинал.

**Архитектура:** геометрия плиты и кристаллов (`druza.py`) записывается в «слоты» — на место родных
плечевых пластин и заклёпок секции 0; чешуя — сдвигом вершин кожи руки в секциях 2 и 3; камень и кристалл
дорисовываются в трёх текстурах атласа. Счётчики вершин, индексов и размеры экспортов не меняются.

**Инструменты:** Python из `../../.venv`, numpy, Pillow, pytest; модули проекта `mkx_package`,
`mkx_texture` (только импорт); свои `mkx_skelmesh`, `render`, `donor`, `tremor_parts`, `pose_check_lib`.

**Спецификация:** `druza-design.md` (утверждена 2026-12-05). Образец вида — `img/druza_sheet.png`.

Все пути — относительно `heroes/tremor/research/real-skin/`. Команды запускаются из этой папки.
Тесты: `../../../../.venv/bin/python -m pytest <файл> -q`. Репозитория git нет — коммитов нет.

## Общие ограничения

- Писать только в `research/real-skin/`. Остальной `tools` — только читать и импортировать.
  `backup/` не менять. `switcher/`, `dist/`, `skins/` не трогать.
- `inject.py`, `install_switcher.sh` не запускать. `X64TOC.txt` игры не трогать.
- В папку игры ничего не писать без явного «да» пользователя на конкретный шаг (задачи 0 и 5).
- Размер собранного файла — ровно 57 606 144 байта.
- Меняются только экспорты `Tremor_A` (SkeletalMesh), `Tremor_A1_Diff`, `Tremor_A1_Norm`, `Tremor_A1_Pmsk`.
  Числа и цвета материалов не меняются. `Tremor_A1_GlowMask` не меняется.
- Форма из `druza.py` (число кристаллов и ярусов, длины, наклоны) без пользователя не меняется.
- Бюджет слота на плечо: 628 вершин, 1022 треугольника.
- Все сообщения, отчёты и комментарии в коде — по-русски; комментарий только там, где неочевидно «зачем».

## На что смотреть при проверке

1. **Мелкие уровни текстур.** При уменьшении текстуры краска может «затечь» на чужие детали у границы
   островка. Ожидается: чужие детали не меняют цвет ни на одном уровне. Тест — в задаче 3.
2. **Левая сторона, `v` больше 1.** Развёртка левого плеча и руки сдвинута на 1 по `v`. Ожидается: слева
   та же картинка, что справа. Тест — в задаче 2.
3. **«Жёсткие» вершины слота.** Часть вершин чанка 0 хранится как привязанные к одной кости. Ожидается:
   у них вес 255 на одну кость, иначе сетку порвёт. Тест — в задаче 1.
4. **Вырожденные треугольники и буфер соседства.** Лишние треугольники слота схлопнуты в точку.
   Ожидается: буфер соседства ссылается только на вершины того же слота. Тест — в задаче 1.
5. **Руки подняты.** Плита привязана к ключице. Ожидается: кристаллы не протыкают голову и капюшон
   насквозь при руках, поднятых на 60°. Проверка — вид на листе в задаче 4, затем в игре.

---

### Задача 0. Проверка пробного пакета в игре

Кода нет. Нужен «да» пользователя.

- [ ] **Шаг 1.** Спросить пользователя и дождаться «да» на копирование `build/transplant/CHAR_Tremor_A.xxx`
  в папку `Asset` игры поверх `CHAR_Tremor_A.xxx`. Перед этим: в переключателе Тремору «По умолчанию»,
  игра закрыта. Откат: скопировать туда же `../../backup/CHAR_Tremor_A.xxx`.
- [ ] **Шаг 2.** Пользователь запускает игру, выходит Тремором в тренировку и сообщает: запустилась ли
  игра; видны ли наплечники Шиннока; рвётся ли или мерцает сетка при ударах и бросках; нормальны ли тени.
- [ ] **Шаг 3.** Записать результат в `README.md`, раздел «Проверка в игре». Всё хорошо — к задаче 1.
  Дефекты — разобрать причину на этом пакете, дальше не идти. Игра не принимает пакет — остановиться
  и вернуться к пользователю.

Задачи 1–4 игру не трогают; их можно делать, пока пользователь проверяет.

### Задача 1. Запись произвольной геометрии в слоты

**Файлы:** создать `slots.py`, `test_slots.py`, `druza_testlib.py`. `build_transplant.py` не менять (из него
импортируются `pack_skin`, `quantize`).

Общие помощники тестов — в `druza_testlib.py` (ими пользуются тесты всех задач):

```python
def section_rows(edit, i) -> np.ndarray            # номера строк edit.tris, принадлежащих секции i
def copy_buffers(edit)                             # снимок: .sections [(base_index, triangles)], .count, .streams
def tetrahedron() -> (pos f4[12,3], nrm f4[12,3], tris i4[4,3], uv f4[12,2])   # у плеча, ребро 5 см
def body_after_relief(edit0) -> f8[k,3]            # вершины тела (секции 2, 3, 6, 7) после arm_relief на обе руки
def outward_from_arm_axis(P) -> f4[k,3]            # единичный вектор от оси руки (druza.arm_frame) к вершине
def raster(tris_uv, size, where=None) -> bool[size, size]      # закрашенные треугольники в атласе
def raster_foreign(edit0, size, shrink=0) -> bool[size, size]  # все треугольники секций 0–3, 6, 7, кроме слотов
def crop(image_or_mask, rect, size)                # вырезка прямоугольника (u0, v0, u1, v1)
def rect_pixels(rect, size) -> (длинная сторона, короткая сторона)
def union(rect_a, rect_b) -> rect
```

**Даёт следующим задачам:**

```python
class MeshEdit:
    """Изменяемые копии буферов меша Tremor_A."""
    pkg; mesh; streams; names            # Package, Mesh, dict из read_streams, имена костей
    P: f4[n,3]; T: u1[n,8]; SK: u1[n,8]; UV: f4[n,4]; PM: u2[n]; tris: u2[t,3]; adj: u2[t,12]
    @classmethod
    def load(cls, pkg) -> 'MeshEdit'
    def write(self) -> None              # кладёт все буферы обратно в pkg.data (UV — дважды, как в оригинале)

@dataclass
class Slot:
    side: int                 # -1 левое, +1 правое
    verts: np.ndarray         # вершины слота, сначала «мягкие», потом «жёсткие»
    tri_rows: np.ndarray      # номера строк в MeshEdit.tris
    point_ids: list[int]      # освободившиеся номера точек
    uv1_lo: np.ndarray; uv1_hi: np.ndarray   # диапазон второй развёртки слота (2 и 98 перцентили)

def find_slot(edit: MeshEdit, side: int) -> Slot
def tangent_frames(P, UV0, tris, N) -> u1[n,8]     # упакованные касательная и нормаль
def fill_slot(edit: MeshEdit, slot: Slot, pos: f4[k,3], nrm: f4[k,3], tris: i4[q,3],
              uv0: f4[k,2], uv1: f4[k,2], bone: str) -> None
```

Правило отбора слота — как в `build_transplant.py` (компонента секции 0, вес кости плеча ≥ 0.6,
центр `z > 178`, `14 < side·y < 36`). `fill_slot` привязывает все вершины целиком к `bone`; вершины с
одинаковой позицией получают один номер точки; остаток слота схлопывается в первую записанную вершину;
буфер соседства — простое заполнение `[a,b,c, a,b, b,c, c,a, a,b,c]`.

- [ ] **Шаг 1. Тесты** в `test_slots.py` (фикстура: `Package.load` оригинала из `../../backup/`):

```python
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
    pos, nrm, tris, uv = tetrahedron()           # 12 вершин, 4 треугольника, плоские грани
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
    assert (np.ptp(t, axis=1) == 0).sum() == 1022 - 4          # остальные вырождены

def test_rigid_slots_single_bone(edit):            # «на что смотреть» №3
    slot = find_slot(edit, 1); fill_slot(edit, slot, *tetrahedron(), tetrahedron()[3], 'RightShoulder')
    ch = edit.mesh.chunks[0]; idx, w = unpack_bones(edit.SK)
    assert (w[slot.verts].sum(1) == 255).all() and (idx[slot.verts] < len(ch.bone_map)).all()
    rigid = slot.verts[slot.verts < ch.base_vertex + ch.rigid]
    assert (w[rigid, 0] == 255).all()

def test_adjacency_stays_in_slot(edit):            # «на что смотреть» №4
    slot = find_slot(edit, -1); fill_slot(edit, slot, *tetrahedron(), tetrahedron()[3], 'LeftShoulder')
    assert np.isin(edit.adj[slot.tri_rows], slot.verts).all()
```

- [ ] **Шаг 2.** Запустить: `../../../../.venv/bin/python -m pytest test_slots.py -q` — падает (нет `slots`).
- [ ] **Шаг 3.** Написать `slots.py`. Четвёртый байт касательной и нормали (знак) — как в оригинале;
  `test_tangent_convention` показывает, угадано ли соглашение.
- [ ] **Шаг 4.** Запустить тесты — проходят.

### Задача 2. Геометрия «Друзы»

**Файлы:** создать `druza_mesh.py`, `test_druza_mesh.py`; изменить `druza.py` (только развёртка, форма
не меняется).

**Берёт:** `MeshEdit`, `Slot`, `find_slot`, `fill_slot`, `tangent_frames` из задачи 1;
`druza.build_side`, `druza.arm_relief`.

**Даёт:**

```python
@dataclass
class Layout:
    slab_rect: tuple[float, float, float, float]      # u0, v0, u1, v1 в атласе, правая сторона (v в 0..1)
    crystal_rect: tuple[float, float, float, float]
    slot_tris_uv: f4[q,3,2]     # старые треугольники слота в атласе: их можно перекрашивать
    relief_tris: i4[r,3]        # треугольники чешуи (вершины правой стороны), развёртка — из edit.UV
    height: f4[n]               # высота чешуи на вершину, см
    tier: i4[n]                 # номер яруса, -1 вне чешуи

def free_rects(edit: MeshEdit, slot: Slot, size: int = 2048) -> tuple[rect, rect]
def apply(edit: MeshEdit) -> Layout
```

Решения:

- Порядок в `apply` — как в `druza_sketch.py`: сначала чешуя (вершины кожи секций 2 и 3 с
  `19 < side·y < 60`, `z > 140`), затем плита строится по сдвинутым вершинам тела (секции 2, 3, 6, 7).
- `free_rects`: растеризует в атлас старые треугольники правого слота (пластина) и все остальные
  треугольники секций 0–3, 6, 7; свободно то, что покрыто слотом и не покрыто чужим, с отступом 4 точки.
  В свободной области берётся наибольший вписанный прямоугольник; 85 % его длинной стороны — плите,
  15 % — кристаллам, между ними зазор 4 точки.
- Развёртка 0 плиты: сетка плиты — в `slab_rect` с полем 8 % по краям; внутренние вершины кромки уходят в
  это поле (сейчас в `build_slab` у кромки одна точка на все четыре угла — исправить).
- Развёртка 0 кристаллов (`build_crystal`): грань `k` из `sides` занимает полосу
  `u ∈ [k/sides, (k+1)/sides]`; `v = 0` у основания, `v = shaft` на изломе, `v = 1` на острие. Все
  кристаллы делят один `crystal_rect`.
- Левая сторона: те же `u`, `v + 1`. Развёртка 1: как в `build_transplant.py`, в диапазон `uv1_lo..uv1_hi`.
- Чешуя: позиции — из `arm_relief`; нормали — сумма нормалей граней по точке (`PM`), одна на все вершины
  точки; касательные — `tangent_frames` по новым позициям. Привязка, развёртка, индексы не меняются.
  Нормали пересчитываются у всех вершин треугольников, где сдвинута хоть одна вершина.

- [ ] **Шаг 1. Тесты** в `test_druza_mesh.py`:

```python
def test_shape_matches_sketch(edit0, edit):       # edit0 — оригинал, edit — после apply
    body = body_after_relief(edit0)                # тот же порядок, что в druza_sketch.py
    for side in (-1, 1):
        slab, cr = druza.build_side(body, side)
        want = np.concatenate([slab.arrays()[0], cr.arrays()[0]])
        got = edit.P[find_slot(edit0, side).verts[:len(want)]]
        assert np.allclose(np.sort(got, axis=0), np.sort(want, axis=0), atol=1e-3)

def test_budget(edit0):
    for side in (-1, 1):
        slab, cr = druza.build_side(body_after_relief(edit0), side)
        assert len(slab.pos) + len(cr.pos) <= 628 and len(slab.tri) + len(cr.tri) <= 1022

def test_relief_only_moves_positions(edit0, edit, layout):
    v = np.where(layout.height > 0.05)[0]
    assert len(v) > 1000                           # в эскизе сдвинуто 1338 вершин на обе руки
    assert np.array_equal(edit.SK[v], edit0.SK[v]) and np.array_equal(edit.UV[v], edit0.UV[v])
    rows = np.concatenate([section_rows(edit0, 2), section_rows(edit0, 3)])
    assert np.array_equal(edit.tris[rows], edit0.tris[rows])

def test_relief_normals(edit, layout):
    v = np.where(layout.height > 0.05)[0]
    n = unpack_normals(edit.T)[v]
    assert np.allclose(np.linalg.norm(n, axis=1), 1, atol=0.03)
    assert (np.sum(n * outward_from_arm_axis(edit.P[v]), axis=1) > 0).mean() > 0.95
    for pid in np.unique(edit.PM[v])[:200]:        # шов развёртки: одна точка — одна нормаль
        same = np.where(edit.PM == pid)[0]
        assert np.ptp(edit.T[same, 4:7].astype(int), axis=0).max() <= 1

def test_uv_layout(edit0, edit, layout):           # «на что смотреть» №2
    L, R = find_slot(edit0, -1), find_slot(edit0, 1)
    used = lambda s: s.verts[:544]
    assert np.allclose(edit.UV[used(L), 0], edit.UV[used(R), 0], atol=2e-3)
    assert np.allclose(edit.UV[used(L), 1], edit.UV[used(R), 1] + 1, atol=2e-3)
    u0, v0, u1, v1 = union(layout.slab_rect, layout.crystal_rect)
    uv = edit.UV[used(R), :2]
    assert (uv[:, 0] >= u0).all() and (uv[:, 0] <= u1).all() and (uv[:, 1] >= v0).all() and (uv[:, 1] <= v1).all()

def test_free_rects_avoid_foreign(edit0, layout):
    foreign = raster_foreign(edit0, 2048)          # всё, кроме треугольников слотов
    for r in (layout.slab_rect, layout.crystal_rect):
        assert not crop(foreign, r, 2048).any()
        assert rect_pixels(r, 2048)[0] >= 60 and rect_pixels(r, 2048)[1] >= 24
```

- [ ] **Шаг 2.** Запустить `../../../../.venv/bin/python -m pytest test_druza_mesh.py -q` — падает.
- [ ] **Шаг 3.** Исправить развёртку в `druza.py`, написать `druza_mesh.py`.
- [ ] **Шаг 4.** Тесты проходят. Перерисовать эскиз (`../../../../.venv/bin/python druza_sketch.py`) и
  убедиться, что `img/druza_sheet.png` не изменился по форме.

### Задача 3. Текстуры

**Файлы:** создать `druza_paint.py`, `test_druza_paint.py`.

**Берёт:** `Layout` из задачи 2; исходные картинки `../../out/Tremor_A1_{Diff,Norm,Pmsk}.png`.

**Даёт:**

```python
def paint(edit: MeshEdit, layout: Layout, diff: Image, norm: Image, pmsk: Image) -> tuple[Image, Image, Image]
def allowed_mask(edit0: MeshEdit, layout: Layout, size: int) -> bool[size, size]   # где красить можно
```

Решения:

- Источник камня — участок предплечья в том же атласе: прямоугольник между 25-м и 75-м перцентилями
  развёртки вершин левого предплечья (`62 < |y| < 78`), как в `druza_sketch.py`. Из него берутся и
  `Diff`, и `Norm`, и `Pmsk` (в своём разрешении).
- `slab_rect`: камень; `crystal_rect`: цвет (0.50, 0.86, 0.98), светлее к `v = 1`, тёмные линии на
  границах граней `u = k/6`; `Norm` у кристаллов ровная (128, 128, 255); `Pmsk` — канал за каналом как у
  самого глянцевого места оригинальной металлической секции (выяснить по `out/Tremor_A1_Pmsk.*.png`).
- `Pmsk` под плитой: значения самого матового места металлической секции оригинала; канал A не выше,
  чем был.
- Чешуя: каждый треугольник `relief_tris` закрашивается в атласе камнем по развёртке эскиза
  (`druza_sketch.py`: зеркальный повтор, 16 см на участок, сдвиг по ярусу); вес краски растёт от 0 при
  высоте 0.3 см до 1 при 1.0 см; щель под нижней кромкой яруса затемняется на 35 %.
  `Pmsk` под чешуёй: A = 255 при весе 1, остальные каналы — как на предплечье.
- Остальные старые треугольники слота (заклёпки и часть пластины вне прямоугольников) закрашиваются
  камнем — на них смотрят только схлопнутые треугольники.
- Чужие детали не закрашиваются нигде; краска разгоняется от края островков наружу на 8 точек только
  по пустому месту атласа (которое не покрыто ни одним треугольником).

- [ ] **Шаг 1. Тесты** в `test_druza_paint.py`:

```python
def test_sizes_and_modes(out, src):
    for a, b in zip(out, src):
        assert a.size == b.size and a.mode == b.mode       # Diff 2048, Norm 4096, Pmsk 2048

def test_only_allowed_pixels_change(out, src, edit0, layout):
    for a, b in zip(out, src):
        changed = (np.asarray(a) != np.asarray(b)).any(-1)
        assert not (changed & ~allowed_mask(edit0, layout, a.size[0])).any()

def test_foreign_untouched_on_small_mips(out, src, edit0):     # «на что смотреть» №1
    foreign = raster_foreign(edit0, 256, shrink=1)             # чужие треугольники, сжатые на 1 точку
    for a, b in zip(out, src):
        d = np.abs(np.asarray(a.resize((256, 256), Image.LANCZOS), int) - np.asarray(b.resize((256, 256), Image.LANCZOS), int))
        assert d[foreign].max() <= 6

def test_relief_is_sleeve_layer(out, layout, edit):
    a = np.asarray(out[2])[..., 3]
    core = raster(edit.UV[layout.relief_tris][..., :2] % 1, 2048, where=(layout.height[layout.relief_tris] > 1.0).all(1))
    assert (a[core] == 255).mean() > 0.98

def test_crystals_are_blue(out, layout):
    r, g, b = crop(np.asarray(out[0]), layout.crystal_rect, 2048)[..., :3].reshape(-1, 3).mean(0)
    assert b > r + 40 and g > r
```

- [ ] **Шаг 2.** Запустить `../../../../.venv/bin/python -m pytest test_druza_paint.py -q` — падает.
- [ ] **Шаг 3.** Написать `druza_paint.py`.
- [ ] **Шаг 4.** Тесты проходят. Сохранить три картинки в `build/druza/textures/` и посмотреть глазами.

### Задача 4. Сборка пакета и лист с видами

**Файлы:** создать `build_druza.py`, `test_druza_build.py`, `render_druza_build.py`.

**Берёт:** `MeshEdit`, `druza_mesh.apply`, `druza_paint.paint`, `mkx_texture.replace_texture`,
`mkx_texture.read_texture`, `mkx_texture.decode_mip`, `pose_check_lib.posed`.

**Даёт:** `build/druza/CHAR_Tremor_A.xxx`, `img/druza_build_sheet.png`.

`build_druza.py`: загрузить оригинал из `../../backup/`, `MeshEdit.load` → `apply` → `write`; `paint`;
`replace_texture` для трёх текстур; `pkg.save(out, target_size=57606144)`; напечатать по-русски, сколько
вершин и треугольников занято в каждом слоте и сколько вершин сдвинуто.

`render_druza_build.py <пакет>`: меш и текстура `Diff` читаются **из собранного пакета**; семь видов:
шесть как в `druza_sketch.py` и седьмой — руки подняты на 60° (`posed(..., -60)`), спереди. Вершины,
привязанные к ключице, в позах не двигаются — как в игре.

- [ ] **Шаг 1. Тесты** в `test_druza_build.py` (фикстура запускает `build_druza.main()` один раз):

```python
ALLOWED = {('Tremor_A', 'SkeletalMesh'), ('Tremor_A1_Diff', 'Texture2D'),
           ('Tremor_A1_Norm', 'Texture2D'), ('Tremor_A1_Pmsk', 'Texture2D')}

def test_file_size(built_path):
    assert os.path.getsize(built_path) == 57606144

def test_only_allowed_exports_change(orig, built):
    assert len(orig.data) == len(built.data)
    assert [(e.name, e.offset, e.size) for e in orig.exports] == [(e.name, e.offset, e.size) for e in built.exports]
    keep = np.ones(len(orig.data), bool)
    for e in orig.exports:
        if (e.name, e.class_name) in ALLOWED:
            keep[e.offset:e.offset + e.size] = False
    a, b = np.frombuffer(orig.data, 'u1'), np.frombuffer(built.data, 'u1')
    assert np.array_equal(a[keep], b[keep])

def test_mesh_counts_unchanged(orig, built):
    m0, m1 = read_mesh(orig, 'Tremor_A'), read_mesh(built, 'Tremor_A')
    assert [(s.material, s.chunk, s.base_index, s.triangles) for s in m0.sections] == \
           [(s.material, s.chunk, s.base_index, s.triangles) for s in m1.sections]
    assert read_streams(orig, m0)['count'] == read_streams(built, m1)['count'] == 23362
    assert read_streams(orig, m0)['tail'] == read_streams(built, m1)['tail']

def test_textures_decode(built):
    for name, size in (('Tremor_A1_Diff', 2048), ('Tremor_A1_Pmsk', 2048)):
        t = mkx_texture.read_texture(built, name)
        assert mkx_texture.decode_mip(built, t.mips[0]).size == (t.mips[0].width, t.mips[0].height)
```

- [ ] **Шаг 2.** Запустить `../../../../.venv/bin/python -m pytest test_druza_build.py -q` — падает.
- [ ] **Шаг 3.** Написать `build_druza.py` и `render_druza_build.py`.
- [ ] **Шаг 4.** Тесты проходят; затем все тесты разом:
  `../../../../.venv/bin/python -m pytest test_slots.py test_druza_mesh.py test_druza_paint.py test_druza_build.py -q`.
- [ ] **Шаг 5.** `../../../../.venv/bin/python render_druza_build.py build/druza/CHAR_Tremor_A.xxx` →
  `img/druza_build_sheet.png`. Сравнить глазами с `img/druza_sheet.png`: силуэт совпадает; на виде
  «руки подняты» кристаллы не проходят сквозь голову (№5). Показать лист пользователю.
- [ ] **Шаг 6.** Дописать в `README.md` раздел «Друза»: что собрано, какие проверки пройдены, чего
  не проверяли.

### Задача 5. Проверка «Друзы» в игре

Кода нет. Нужен отдельный «да» пользователя.

- [ ] **Шаг 1.** Спросить и дождаться «да» на копирование `build/druza/CHAR_Tremor_A.xxx` в папку
  `Asset` игры (условия и откат — как в задаче 0).
- [ ] **Шаг 2.** Пользователь смотрит в игре: сетка при ударах и бросках; чешуя при сгибании руки;
  кристаллы у капюшона при поднятых руках; сгладились ли ступеньки чешуи; блестит ли плита как железо;
  все три вариации (чешуя должна совпадать по материалу с рукавом на предплечье).
- [ ] **Шаг 3.** Записать результат и снимки в `README.md`. Если плита блестит как железо и пользователю
  это не нравится — вернуться к нему с двумя вариантами из спецификации (числа материала металла или
  перевод треугольников плиты в секцию кожи); сами материалы не менять.
