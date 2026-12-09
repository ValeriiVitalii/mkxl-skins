# Tremor Skin Mod Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Извлечь текстуры Тремора из `CHAR_Tremor_A.xxx`, заменить их и собрать файл, который игра принимает.

**Architecture:** Python-утилиты в `tremor-mod/`: слой LZO, слой пакета (сводка, таблица чанков, распаковка/сборка),
слой текстур (поиск Texture2D, мипы, BC7). CLI `extract.py` / `inject.py` поверх них.

**Tech Stack:** Python 3 (stdlib + numpy, Pillow для PNG/BC7-декода, BC7-энкодер — выбрать при задаче 3), pytest.

**Spec:** `heroes/tremor/docs/2026-12-04-tremor-skin-design.md`

## Global Constraints
- Оригинал `Asset/CHAR_Tremor_A.xxx` и `.tfc` копируются в `tremor-mod/backup/` до любой записи в папку игры.
- Запись в папку игры — только когда игра закрыта (нет процесса `MK10.exe`).
- Чанки: заголовок `<QQQQ` (tag 0x9E2A83C1, block 0x20000, comp, uncomp), затем пары `<QQ` на блок; сжатие LZO1X.
- Формат NRS разбирается по данным файла; где неясно — сверка с `MK10.pdb` не требуется, достаточно round-trip.

## Review Focus
- Сборка без изменений даёт тот же распакованный поток, что и оригинал (иначе игра упадёт) — тест round-trip в задаче 2.
- Изменённая текстура той же размерности даёт поток той же длины — тест в задаче 3.
- Текстура, часть мипов которой лежит в `.tfc`, — извлечение не должно молча выдать пустые/битые данные — проверка в задаче 3.
- Повторный запуск `inject.py` берёт за основу бэкап, а не уже изменённый файл — тест в задаче 4.
- Запуск при открытой игре — отказ с понятным сообщением — задача 4.

---

### Task 1: LZO и чанки пакета
**Files:** Create `tremor-mod/mkx_lzo.py`, `tremor-mod/test_mkx_lzo.py`
**Produces:** `decompress(src: bytes, out_len: int) -> bytes`, `compress(data: bytes) -> bytes` (валидный LZO1X-поток; допустим поток из одних литералов).
- [ ] Тест `test_roundtrip_random`: `decompress(compress(x), len(x)) == x` для случайных 0x20000 байт и для пустого/короткого ввода.
- [ ] Тест `test_real_block`: первый блок чанка по смещению 0xcc0e оригинала распаковывается в 0x20000 байт, начинается с `\x13\x00\x00\x00activate_gold_skin`.
- [ ] Реализовать (декодер — из `lzo_probe.py`), прогнать тесты.

### Task 2: Пакет — распаковка и сборка
**Files:** Create `tremor-mod/mkx_package.py`, `tremor-mod/test_mkx_package.py`
**Consumes:** Task 1. **Produces:** `Package.load(path) -> Package` (поля: `header: bytes`, `chunks: list[Chunk(uncomp_offset, uncomp_size)]`, `data: bytearray` — распакованный поток), `Package.save(path)`; `names: list[str]`, `exports: list[Export(name, class_name, offset, size)]`.
- [ ] Найти таблицу чанков в заголовке (смещения чанков в файле известны по тегу) и формат записей.
- [ ] Тест `test_save_roundtrip`: `load(orig) → save(tmp) → load(tmp).data == load(orig).data`, и размеры чанков в заголовке совпадают с фактическими.
- [ ] Разобрать таблицы имён/экспортов; тест: среди экспортов есть `Tremor_A1_Diff` класса `Texture2D`.

### Task 3: Текстуры
**Files:** Create `tremor-mod/mkx_texture.py`, `tremor-mod/test_mkx_texture.py`
**Consumes:** Task 2. **Produces:** `read_texture(pkg, name) -> Texture(width, height, format, mips: list[Mip(offset, size, w, h, in_tfc)])`, `decode(mip) -> PIL.Image`, `encode(img, fmt) -> bytes`, `replace_texture(pkg, name, img)`.
- [ ] Разобрать свойства Texture2D (SizeX/SizeY/Format) и bulk-данные мипов, отметить мипы в `.tfc`.
- [ ] Тест `test_encode_size`: `len(encode(decode(mip), fmt)) == mip.size` для мипа 0 `Tremor_A1_Diff`.
- [ ] `extract.py`: сохранить 4 текстуры в `tremor-mod/out/*.png`.

### Task 4: Инъекция и тест в игре
**Files:** Create `tremor-mod/inject.py`, `tremor-mod/test_inject.py`
- [ ] `inject.py <png...>`: бэкап (если нет) → загрузка из бэкапа → замена → запись в папку игры; отказ, если запущен `MK10.exe`.
- [ ] Тест `test_inject_uses_backup`: два запуска подряд дают одинаковый результат.
- [ ] Тестовая перекраска `Tremor_A1_Diff` в красный → пользователь проверяет в игре.
