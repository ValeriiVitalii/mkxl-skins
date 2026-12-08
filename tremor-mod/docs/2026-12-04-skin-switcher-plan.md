# Переключатель скинов MKXL — план реализации

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Цель:** окно поверх Mortal Kombat XL по F7, в котором выбирается скин героя. Скин ставится готовыми патчами,
новый вид появляется со следующего боя.

**Архитектура:** скины собираются нашими Python-инструментами и упаковываются в патчи к оригинальным пакетам
(`pack_skin.py`). В игре работает ASI-дополнение `MKXSkins.asi`. Его переносимое ядро на C++ накладывает патчи,
хранит копии оригиналов и определяет текущий скин по хешам. Оболочка для Windows рисует окно на Dear ImGui через
перехват `IDXGISwapChain::Present`.

**Технологии:**
- Python 3.9 (`.venv`), pytest;
- C++17: mingw-w64 для сборки дополнения, clang для тестов ядра на Маке;
- Dear ImGui (Win32 + DX11), MinHook, stb_image, nlohmann/json, doctest, SHA-256 (public domain);
- Ultimate ASI Loader.

**Спецификация:** [docs/2026-12-04-skin-switcher-design.md](2026-12-04-skin-switcher-design.md). Исполнитель
читает её вместе с планом.

## Общие ограничения

- Проект не под git: шагов с коммитами нет. Состояние фиксируется тестами и записями в
  `docs/2026-12-04-skin-switcher-gate.md`.
- Python-тесты: `.venv/bin/python -m pytest -q` из `tremor-mod/`. Python 3.9: никаких `match` и `X | Y` в аннотациях.
- Тесты называются по тестируемому файлу: `test_<модуль>.py`, `<имя>_test.cpp` рядом с `<имя>.cpp`. Отдельный
  файл без пары допустим только для сценария через несколько файлов (`real_packs_test.cpp`).
- Комментарии в коде только там, где неочевидно «зачем». Имя и сигнатуру не пересказывать.
- Весь текст для игрока по-русски: окно, сообщения об ошибках, README. Журнал по-английски.
- Тесты никогда не пишут в папку игры, только во временные каталоги.
- Пакет после патча ровно того же размера, что оригинал: игра сверяет размеры по `X64TOC.txt`.
- Только `.xxx`, никаких `.tfc`. Код шейдеров игры не трогать.
- Дополнение трогает в игре только `Present`/`ResizeBuffers` и оконную процедуру. Память игры не читает и не
  меняет, в сеть не ходит.
- Пути на Windows только широкими строками (`std::filesystem::path`, `...W`-функции): папка игры лежит в
  `Program Files (x86)`, у друзей бывают кириллические имена.
- Клавиша окна по умолчанию F7. Окно закрывается F7 или крестиком, Esc не используется.
- Папка игры на этом Маке: `~/Library/Application Support/PixelPort/GameData/prefixes/free-steam/drive_c/Program Files (x86)/Steam/steamapps/common/MK10`,
  дальше `$GAME`.
- Команды Wine на этом Маке запускаются с окружением порта:
  - `WINEPREFIX=~/Library/Application Support/PixelPort/GameData/prefixes/free-steam`;
  - `DYLD_FALLBACK_LIBRARY_PATH=~/Library/Application Support/PixelPort/GameData/runtimes/mgp-wine/lib`;
  - `WINEMSYNC=1`, `WINEDEBUG=-all`;
  - бинарник `…/runtimes/mgp-wine/bin/wine`. Без `WINEMSYNC=1` он падает с SIGFPE.

## На что смотреть при проверке

Спецификация эти случаи не описывает, но игрок на них наткнётся:

1. **Путь к игре с пробелами и кириллицей.** Всё работает так же, как с ASCII-путём. Тест в `skin_test.cpp`
   (задача 4).
2. **Битая папка в `Skins/`:** нет `skin.json`, сломан JSON, нет файла патча, `format` ≠ 1. Такой скин
   пропускается с записью в журнал, остальные видны. Тест в `skin_test.cpp` (задача 4).
3. **Повторный клик по текущему скину или двойной клик во время применения.** Файлы не трогаются, второй
   запрос не стартует. Тест «уже стоит» в `apply_test.cpp` (задача 4), блокировка кнопок в задаче 5.
4. **Steam проверил целостность или обновил файлы между запусками.** Окно показывает реальное состояние, а
   не закешированное. Тест смены времени изменения в `hash_cache_test.cpp` (задача 4).
5. **Сбой записи посреди применения:** диск, права, файл занят. Файлы героя в согласованном состоянии, без
   `*.skin.tmp`. Тесты в `apply_test.cpp` (задача 4).

## Карта файлов

```
tremor-mod/
  skinpatch.py, test_skinpatch.py        формат патча: создание и эталонное наложение
  pack_skin.py, test_pack_skin.py        упаковка скина в папку для Skins/
  install_switcher.sh                    установка на этот Мак
  make_dist.sh, dist_files/              архив для друзей: README.txt, mac-pixelport-setup.command
  dist/Skins/<id>/                       собранные скины (выход упаковщика)
  switcher/
    Makefile                             make (asi), make test, make test-real, make probe-zip
    third_party/fetch.sh, VERSIONS.txt   загрузка и версии стороннего кода
    core/                                переносимое ядро и его тесты
      sha256, fsutil, patch, skin, hash_cache, state, apply, settings  (.h/.cpp/_test.cpp)
      real_packs_test.cpp
    tests/main.cpp                       точка входа doctest
    win/                                 оболочка Windows
      dllmain.cpp, paths, log, hook, overlay, probe, textures, ui  (.h/.cpp)
```

---

### Задача 1: пробное дополнение — оболочка Windows с журналом проверок

**Файлы:**
- Создать: `switcher/Makefile`, `switcher/third_party/fetch.sh`, `switcher/third_party/VERSIONS.txt`,
  `switcher/tests/main.cpp`
- Создать: `switcher/core/sha256.{h,cpp}`, `switcher/core/sha256_test.cpp`, `switcher/core/fsutil.{h,cpp}`,
  `switcher/core/fsutil_test.cpp`
- Создать: `switcher/win/{dllmain.cpp, paths.{h,cpp}, log.{h,cpp}, hook.{h,cpp}, overlay.{h,cpp}, probe.{h,cpp}}`

**Интерфейсы:**
- Даёт (ядро):
  - `std::string sha256_hex(const uint8_t* data, size_t size)` — 64 строчные hex-цифры;
  - `std::string sha256_file(const std::filesystem::path& file)` — бросает `std::runtime_error`, если файл не читается;
  - `bool replace_file(const std::filesystem::path& from, const std::filesystem::path& to, std::string* error)`:
    на Windows `MoveFileExW(..., MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)`, иначе `std::rename`.
    При ошибке `false` и текст с кодом ошибки.
- Даёт (оболочка):
  - `struct GamePaths { std::filesystem::path root, asset, skins, originals; }`;
  - `GamePaths game_paths(HMODULE self)`: корень = папка модуля `/../..`, `asset = root/Asset`,
    `skins = root/Skins`, `originals = skins/_originals`;
  - `void log_open(const std::filesystem::path& file)`, `void log_line(const std::string& utf8)` —
    потокобезопасно, с временем;
  - `bool install_d3d11_hooks()`;
  - `void overlay_set_draw(void (*draw)())`, `void overlay_set_hotkey(int vk)`, `bool overlay_visible()`.

- [ ] **Шаг 1: поставить кросс-компилятор.** `brew install mingw-w64`, затем
  `x86_64-w64-mingw32-g++ --version` печатает версию 14.x.
- [ ] **Шаг 2: стороннее в `switcher/third_party/` через `fetch.sh`.**
  - Источники — официальные репозитории GitHub, `curl -L`, без своих правок:
    - Dear ImGui `v1.91.5`: ядро, `backends/imgui_impl_win32.*`, `backends/imgui_impl_dx11.*`;
    - MinHook `v1.3.3`: исходники;
    - nlohmann/json `v3.11.3`: `single_include/nlohmann/json.hpp`;
    - doctest `v2.4.11`: `doctest.h`;
    - `stb_image.h` из nothings/stb;
    - `sha256.{c,h}` из B-Con/crypto-algorithms.
  - Для stb и crypto-algorithms в `VERSIONS.txt` записывается хеш коммита.
  - Повторный запуск `fetch.sh` ничего не меняет.
- [ ] **Шаг 3: падающие тесты ядра.**

```cpp
// sha256_test.cpp
TEST_CASE("sha256 known vectors") {
    CHECK(sha256_hex(nullptr, 0) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sha256_hex((const uint8_t*)"abc", 3) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    std::string a(1000000, 'a');
    CHECK(sha256_hex((const uint8_t*)a.data(), a.size()) == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
}
TEST_CASE("sha256_file equals sha256 of the bytes") { /* temp file 3 MB random -> равенство */ }
TEST_CASE("sha256_file throws on a missing file") { CHECK_THROWS_AS(sha256_file("/nonexistent/x"), std::runtime_error); }
// fsutil_test.cpp
TEST_CASE("replace_file replaces an existing target") { /* to.bin "old", from.bin "new" -> true, to == "new", from исчез */ }
TEST_CASE("replace_file reports a missing source") { /* -> false, error не пустой, to не изменился */ }
```

- [ ] **Шаг 4.** `make -C switcher test` — ошибка сборки: символов нет.
- [ ] **Шаг 5: реализовать `sha256` и `fsutil`.** SHA-256 — обёртка над crypto-algorithms. Файл читается
  кусками по 1 МБ.
- [ ] **Шаг 6.** `make -C switcher test` — все тесты проходят.
- [ ] **Шаг 7: оболочка и проба.**
  - `DllMain` на `DLL_PROCESS_ATTACH` запускает поток инициализации. В самом `DllMain` никакой работы.
  - Поток инициализации:
    - `game_paths`, `log_open(skins/switcher.log)`, при этом создаёт `Skins/`;
    - пишет в журнал `MKXSkins probe started root=<путь>`;
    - вызывает `install_d3d11_hooks()`: временное скрытое окно и `D3D11CreateDeviceAndSwapChain` дают адреса
      `Present` (слот 8) и `ResizeBuffers` (слот 13) из таблицы методов, дальше MinHook;
    - пишет в журнал успех или HRESULT ошибки.
  - Оверлей при первом `Present`:
    - журнал: `first Present WxH hwnd=…`;
    - устройство и контекст берутся из swapchain, создаётся RTV;
    - `ImGui_ImplWin32_Init` и `ImGui_ImplDX11_Init`, неудача пишется в журнал;
    - шрифт `%WINDIR%\Fonts\tahoma.ttf` (запасной `arial.ttf`), 18 px, `GetGlyphRangesCyrillic()`, в журнал
      идёт путь шрифта;
    - `io.MouseDrawCursor = true`;
    - подмена оконной процедуры окна swapchain (`SetWindowLongPtrW`). Пока окно открыто, сообщения мыши
      уходят в ImGui и не передаются игре.
  - Горячая клавиша:
    - фронт нажатия F7 через `GetAsyncKeyState` в `Present`;
    - каждое переключение пишется в журнал: `window shown` / `window hidden`.
  - `ResizeBuffers`: освободить RTV до вызова, создать после.
  - Окно пробы «Переключатель скинов — проверка». Строки:
    - перехват OK;
    - шрифт;
    - хеши посчитаны / считаются;
    - пробная запись OK / ошибка;
    - «Кликов в окне: N». Каждый клик пишется в журнал с координатами.
  - Крестик закрывает окно.
  - Фоновая проба:
    - для `CHAR_Tremor_A.xxx`, `Char_Tremor_A_ScriptAssets.xxx`, `TRAIT_TREMOR1_SCRIPTASSETS.xxx`,
      `TRAIT_TREMOR3_SCRIPTASSETS.xxx`, `UI_PS_TREMOR_SCRIPTASSETS.xxx` из `Asset/` пишет в журнал
      `hash <file> size <n> sha256 <hex>`;
    - пишет `Asset/_mkxskins_probe2.tmp` и `Asset/_mkxskins_probe.tmp`, вызывает
      `replace_file(probe2 → probe)`, удаляет оба;
    - в журнал `trial write OK` или текст ошибки.
- [ ] **Шаг 8: сборка.** `make -C switcher` собирает `switcher/build/MKXSkins.asi`. Статический рантайм:
  `-static -static-libgcc -static-libstdc++`.
  - Проверка: `x86_64-w64-mingw32-objdump -p switcher/build/MKXSkins.asi | grep 'DLL Name'` показывает только
    системные библиотеки. Без `libstdc++-6`, `libgcc_s*`, `libwinpthread-1`.
- [ ] **Шаг 9: архив пробы для друга.** `make -C switcher probe-zip` собирает `dist/MKXSkins-probe.zip`:
  - `Binaries/Retail/MKXSkins.asi`;
  - `Binaries/Retail/dinput8.dll` — официальный релиз Ultimate ASI Loader x64 с GitHub ThirteenAG;
  - `README-проверка.txt` на русском:
    1. распаковать в папку игры; если `dinput8.dll` уже есть, оставить свой;
    2. запустить игру, в главном меню нажать F7, кликнуть в окне три раза, закрыть окно F7, выйти из игры;
    3. прислать `Skins/switcher.log`;
    4. после этого удалить `Binaries/Retail/MKXSkins.asi`.

---

### Задача 2: ворота — проверка на этом Маке и у друга (вручную)

**Файлы:**
- Создать: `docs/2026-12-04-skin-switcher-gate.md` — что проверяли, результат, вывод.

**Интерфейсы:** даёт выводы, от которых зависят задачи 3–6. Какие пакеты подменяются на ходу, совпадают ли
хеши друга.

- [ ] **Шаг 1: проба на Маке.**
  - Игра закрыта. Скопировать `switcher/build/MKXSkins.asi` в `$GAME/Binaries/Retail/`.
  - Пользователь: запуск, главное меню, F7, три клика, F7. Проверить, что меню игры на F7 и клики не отреагировало.
  - В `$GAME/Skins/switcher.log` должно быть:
    - `hooks installed`;
    - `first Present`;
    - путь шрифта;
    - `window shown` и `window hidden`;
    - три клика;
    - пять строк `hash`;
    - `trial write OK`.
- [ ] **Шаг 2: подмена всех пяти пакетов на ходу.**
  1. Пользователь в главном меню. Выполнить `.venv/bin/python -c "import inject; inject.restore()"`.
     Это все оригиналы.
  2. Пользователь: бой Тремором. Кристаллы приёмов исходного цвета (зелёно-голубые)? Поза на экране выбора
     оригинальная?
  3. В меню выполнить
     `.venv/bin/python -c "import inject; inject.install('skins/saved/v2-obsidian-bronze-main_option-bordo-graphite')"`.
  4. Снова бой: кристаллы красные?
  5. Записать для каждой части (костюм, эффекты, экран выбора), сменилась ли она без перезапуска.
- [ ] **Шаг 3: проба у друга (Windows).** Отправить `dist/MKXSkins-probe.zip`, получить `switcher.log`. Сравнить
  его хеши с `shasum -a 256 backup/*.xxx`.
- [ ] **Шаг 4: решение.** Записать в gate-файл.

| Результат | Действие |
|---|---|
| На Маке окна нет или нет `first Present` | Стоп. Разобрать по журналу: `D3DCompile` у бэкенда DX11 под Wine, способ найти `Present`. Задачи 3–4 можно вести параллельно, задачу 5 нельзя |
| Какая-то часть меняется только после перезапуска | Записать пакет. Задача 5 показывает пояснение (шаг 6 задачи 5) |
| Хеши друга не совпадают с `backup/` | Стоп до решения пользователя: расширять формат (несколько оригиналов на пакет) или нет |
| У друга нет окна или `trial write` с ошибкой | Разобрать по журналу до задачи 5 |
| Всё совпало | Дальше по плану |

---

### Задача 3: формат патча и упаковщик (Python)

**Файлы:**
- Создать: `skinpatch.py`, `test_skinpatch.py`, `pack_skin.py`, `test_pack_skin.py`

**Интерфейсы:**
- Даёт формат патча, little-endian. Его же читает ядро C++ (задача 4):
  - заголовок `struct '<4sIQQ'`: `b'MKXP'`, версия `1`, `source_size`, `result_size`;
  - дальше команды: байт кода и аргументы:
    - `0x01 COPY '<QI'` (`src_offset`, `length`);
    - `0x02 DATA '<I'` + `length` байт;
    - `0x03 ZERO '<I'`;
    - `0x00 END`.
  - Результат пишется последовательно. Его длина обязана быть равна `result_size`.
- Даёт функции `skinpatch`:
  - `package_blocks(data: bytes) -> List[Tuple[int, int]]` — смещение и длина каждого сжатого блока пакета,
    по таблице чанков `mkx_package`;
  - `make_patch(source: bytes, result: bytes) -> bytes`;
  - `apply_patch(source: bytes, patch: bytes) -> bytes` — бросает `ValueError` на чужую магию или версию,
    `len(source) != source_size`, `COPY` за пределы, обрыв, итоговую длину ≠ `result_size`.
- Даёт `pack_skin`:
  - `pack(skin_dir, out_dir, skin_id, title, hero_id, hero_title, preview, preview_option=None, backup_dir=inject.BACKUP_DIR) -> dict`
    — возвращает записанный `skin.json`, формат из спецификации;
  - CLI с теми же параметрами: `--id --title --hero-id --hero-title --preview --preview-option --out`.

- [ ] **Шаг 1: падающие тесты.**

```python
# test_skinpatch.py
def test_roundtrip_on_synthetic_data():
    src = bytes(random.Random(1).getrandbits(8) for _ in range(200_000))
    res = bytearray(src); res[5000:6000] = b'\x07' * 1000; res[90_000:94_096] = bytes(4096)
    assert skinpatch.apply_patch(src, skinpatch.make_patch(src, bytes(res))) == bytes(res)

def test_package_blocks_of_tremor_costume():
    data = open(BACKUP_CHAR, 'rb').read()
    blocks = skinpatch.package_blocks(data)
    assert len(blocks) == 791
    assert all(a[0] + a[1] <= b[0] for a, b in zip(blocks, blocks[1:])) and blocks[-1][0] + blocks[-1][1] <= len(data)

def test_patch_of_real_costume_reuses_original_blocks(tmp_path):
    out = tmp_path / 'CHAR_Tremor_A.xxx'
    inject.build(BACKUP_CHAR, V2_SPEC['CHAR_Tremor_A'], V2_DIR, str(out))
    src, res = open(BACKUP_CHAR, 'rb').read(), out.read_bytes()
    patch = skinpatch.make_patch(src, res)
    assert skinpatch.apply_patch(src, patch) == res
    assert len(patch) < 25 * 2**20

@pytest.mark.parametrize('damage', ['magic', 'source_size', 'copy_out_of_range', 'truncated', 'result_size'])
def test_apply_rejects_bad_patches(damage):  # каждая порча синтетического патча -> ValueError
    ...

# test_pack_skin.py
def test_pack_writes_skin_folder(tmp_path):
    meta = pack_skin.pack(V2_DIR, str(tmp_path / 's'), 'tremor-blood-crystal', 'Кровавый кристалл', 'Tremor', 'Тремор',
                          preview=V2_DIR + '/ingame_training.jpg', preview_option=V2_DIR + '/preview_option.jpg')
    assert meta['format'] == 1 and meta['hero_id'] == 'Tremor'
    assert set(meta['packages']) == {n + '.xxx' for n in V2_SPEC}
    for name, p in meta['packages'].items():
        orig = open(os.path.join(inject.BACKUP_DIR, name), 'rb').read()
        res = skinpatch.apply_patch(orig, (tmp_path / 's' / p['patch']).read_bytes())
        assert hashlib.sha256(orig).hexdigest() == p['original_sha256'] and p['size'] == len(orig) == len(res)
        assert hashlib.sha256(res).hexdigest() == p['result_sha256']
    assert json.load(open(tmp_path / 's' / 'skin.json', encoding='utf-8')) == meta
    assert max(Image.open(tmp_path / 's' / 'preview.jpg').size) <= 1024
    assert (tmp_path / 's' / 'preview_option.jpg').exists()

def test_pack_skips_unchanged_packages_and_refuses_an_empty_skin(tmp_path):
    # skin.json {"TRAIT_TREMOR1_SCRIPTASSETS": {}} ничего не меняет -> ValueError
    ...

def test_pack_refuses_a_package_without_backup(tmp_path):
    # skin.json {"CHAR_Nobody_A": {}} -> ValueError с именем пакета
    ...
```

- [ ] **Шаг 2.** `.venv/bin/python -m pytest -q test_skinpatch.py test_pack_skin.py` — падают, модулей нет.
- [ ] **Шаг 3: реализовать `skinpatch.py`.**
  - Блоки оригинала индексируются по SHA-1: совпавшие блоки результата дают `COPY`.
  - Промежутки между блоками: совпадает с оригиналом на том же месте → `COPY`, одни нули → `ZERO`, иначе `DATA`.
  - Соседние `COPY`, идущие подряд и в источнике, и в результате, сливаются.
- [ ] **Шаг 4: реализовать `pack_skin.py`.**
  - Собирает каждый пакет через `inject.build` во временный каталог.
  - Пакеты без изменений пропускает. Если не осталось ни одного — `ValueError`.
  - Отказывает, если размер результата отличается от оригинала.
  - Проверяет `apply_patch(orig, patch) == result` перед записью.
  - Превью сохраняет в JPEG качества 90, длинная сторона ≤ 1024.
  - `skin.json` пишет в UTF-8 с `ensure_ascii=False`.
- [ ] **Шаг 5.** `.venv/bin/python -m pytest -q` — проходят все тесты проекта, старые 43 и новые.
- [ ] **Шаг 6: собрать два скина Тремора.**
  - `.venv/bin/python pack_skin.py skins/saved/v2-obsidian-bronze-main_option-bordo-graphite --id tremor-blood-crystal --title "Кровавый кристалл" --hero-id Tremor --hero-title Тремор --preview skins/saved/v2-obsidian-bronze-main_option-bordo-graphite/ingame_training.jpg --preview-option skins/saved/v2-obsidian-bronze-main_option-bordo-graphite/preview_option.jpg --out dist/Skins/tremor-blood-crystal`
  - `.venv/bin/python pack_skin.py skins/saved/v1-dark-main_option-obsidian-bronze --id tremor-blood-crystal-dark --title "Кровавый кристалл, тёмный" --hero-id Tremor --hero-title Тремор --preview skins/saved/v1-dark-main_option-obsidian-bronze/ingame_training.jpg --preview-option skins/saved/v1-dark-main_option-obsidian-bronze/ingame_mirror.jpg --out dist/Skins/tremor-blood-crystal-dark`
  - Ожидается: `du -sh dist/Skins/*` — каждая папка не больше 30 МБ. `result_sha256` пакета `CHAR_Tremor_A.xxx`
    у `tremor-blood-crystal` равен `shasum -a 256 "$GAME/Asset/CHAR_Tremor_A.xxx"`: сейчас в игре стоит v2.

---

### Задача 4: переносимое ядро на C++

**Файлы:**
- Создать: `switcher/core/{patch,skin,hash_cache,state,apply,settings}.{h,cpp}` и для каждого `*_test.cpp`
- Создать: `switcher/core/real_packs_test.cpp` (сценарий через ядро и Python-упаковщик, цель `make test-real`)
- Изменить: `switcher/Makefile` — цели `test` и `test-real`

**Интерфейсы:**
- Берёт из задачи 1: `sha256_hex`, `sha256_file`, `replace_file`. Из задачи 3 — формат патча и `skin.json`.
- Даёт:

```cpp
std::vector<uint8_t> apply_patch(const std::vector<uint8_t>& source, const std::vector<uint8_t>& patch); // throws PatchError : std::runtime_error

struct PackageEntry { std::string file; uint64_t size; std::string original_sha256, result_sha256, patch; };
struct Skin { std::string id, title, hero_id, hero_title; std::filesystem::path dir, preview, preview_option; std::vector<PackageEntry> packages; };
std::vector<Skin> load_skins(const std::filesystem::path& skins_dir, std::vector<std::string>* problems);

class HashCache {
public:
    explicit HashCache(std::filesystem::path cache_file);   // Skins/_hash_cache.json
    std::string sha256(const std::filesystem::path& file);  // ключ: путь, размер, время изменения
    void save();
    size_t computed() const;                                 // сколько раз реально хешировали, для тестов
};

enum class HeroStateKind { Default, Skin, Modified };
struct HeroState { HeroStateKind kind; std::string skin_id; };
HeroState detect_state(const std::vector<Skin>& skins, const std::string& hero_id,
                       const std::filesystem::path& asset_dir, HashCache& cache);

struct Paths { std::filesystem::path asset, skins, originals; };
struct ApplyResult { bool ok; std::string message; };   // message по-русски, для окна
using ReplaceFn = std::function<bool(const std::filesystem::path&, const std::filesystem::path&, std::string*)>;
ApplyResult apply_choice(const std::vector<Skin>& skins, const std::string& hero_id,
                         const std::string& skin_id /* "" = По умолчанию */, const Paths& paths, HashCache& cache,
                         const std::function<void(const std::string&)>& log, const ReplaceFn& replace = replace_file);

struct Settings { int hotkey_vk; };                     // VK_F1 = 0x70
Settings load_settings(const std::filesystem::path& file); // {"hotkey": "F1".."F12"}, иначе F7 (0x76)
```

- Пакеты героя — объединение пакетов всех его скинов.
- `detect_state`:
  - все пакеты героя = `original_sha256` → `Default`;
  - пакеты скина X = его `result_sha256`, остальные пакеты героя оригинальные → `Skin`;
  - иначе `Modified`.
- `apply_choice` идёт по шагам спецификации: копии оригиналов, временные `<file>.skin.tmp`, сверка, замена,
  откат к оригиналу при ошибке замены. Сообщения ровно такие:
  - готово: «Готово. Новый вид — со следующего боя.»;
  - нет оригинала: «Файлы героя «{hero}» не совпадают с оригиналом игры, а сохранённой копии нет. Проверьте целостность файлов в Steam и попробуйте снова.»;
  - чужая версия: «Скин «{skin}» сделан для другой версии игры: {file} не совпадает. Ничего не изменено.»;
  - сбой замены: «Не удалось заменить {file}: {причина}. Файлы героя возвращены к оригиналу. Попробуйте из главного меню.»;
  - конфликт: «{file} уже занят скином «{skin}» героя «{hero}». Сначала верните ему «По умолчанию».»;
  - сбой записи: «Не удалось записать файлы: {причина}. Ничего не изменено.»

- [ ] **Шаг 1: падающие тесты.** Синтетические «пакеты» по 64–256 КБ во временном каталоге, патчи собираются
  хелпером теста по формату из задачи 3.
  - `patch_test.cpp`:
    - `COPY`/`DATA`/`ZERO` собирают ожидаемый результат;
    - `PatchError` на: магию, версию, `source_size`, `COPY` за пределы, обрыв, итог ≠ `result_size`.
  - `skin_test.cpp`:
    - два корректных скина загружаются, служебные каталоги с именем на `_` (`_originals/`) пропускаются;
    - проблемы и пропуск для: нет `skin.json`, битый JSON, `format` 2, нет файла патча;
    - каталог `Мои скины/тремор 1` с пробелами и кириллицей грузится так же.
  - `hash_cache_test.cpp`:
    - хеш = `sha256_file`;
    - повторный запрос не хеширует, `computed()` не растёт;
    - после перезаписи файла тем же размером, но с новым временем изменения хеш новый;
    - `save()` и новый `HashCache` с того же файла: `computed() == 0` при запросе.
  - `state_test.cpp`: `Default`, `Skin` для каждого из двух скинов, `Modified` при одном чужом байте.
  - `apply_test.cpp`:
    1. «По умолчанию» → скин A: файлы = результаты A, в `originals/` лежат копии с `original_sha256`, нет `*.skin.tmp`.
    2. A → B, где у A и B один пакет одинаковый: этот пакет не переписывается (время изменения то же).
       Затем B → «По умолчанию»: оригиналы на месте.
    3. Повторный выбор A при стоящем A: `ok`, время изменения файлов не изменилось.
    4. Файл в `asset/` чужой, копии нет: `ok == false`, сообщение содержит «Проверьте целостность файлов в Steam», файлы не тронуты.
    5. В `skin.json` `original_sha256` не совпадает с копией оригинала: отказ «другой версии игры», файлы не тронуты.
    6. `replace` с ошибкой на втором пакете: все пакеты героя = оригинал, сообщение «возвращены к оригиналу».
    7. Пакет общий со скином другого героя, у которого скин стоит: отказ «уже занят».
    8. `asset/` только для чтения: `ok == false`, файлы не тронуты, временных файлов нет.
  - `settings_test.cpp`: `"F9"` → `0x78`; нет файла, `"Esc"` или битый JSON → `0x76`.
- [ ] **Шаг 2.** `make -C switcher test` — падают.
- [ ] **Шаг 3: реализовать ядро.** JSON через nlohmann/json. Чтение файлов целиком в `std::vector<uint8_t>`:
  пакеты до ~60 МБ.
- [ ] **Шаг 4.** `make -C switcher test` — все проходят.
- [ ] **Шаг 5: сверка с упаковщиком.** `make -C switcher test-real` берёт каждый скин из `../dist/Skins/` и
  оригиналы из `../backup/`. Для каждого пакета проверяет: `sha256(apply_patch(оригинал)) == result_sha256`.
  Проходит.
- [ ] **Шаг 6: ядро собирается и под mingw.** `make -C switcher` по-прежнему собирает `.asi` без
  предупреждений о `std::filesystem`.

---

### Задача 5: окно переключателя

**Файлы:**
- Создать: `switcher/win/ui.{h,cpp}`, `switcher/win/textures.{h,cpp}`
- Изменить: `switcher/win/dllmain.cpp` — вместо пробы подключается `ui`. Строки `hash` при старте остаются в
  журнале, пробная запись убирается.
- Удалить: `switcher/win/probe.{h,cpp}`

**Интерфейсы:**
- Берёт: всё ядро задачи 4, `overlay_set_draw`, `overlay_set_hotkey`, `log_line`, `GamePaths`.
- Даёт:
  - `void ui_init(const GamePaths& paths)` — читает `settings.json`, ставит клавишу;
  - `void ui_draw()` — отрисовка, вызывается из оверлея, только пока окно открыто.

- [ ] **Шаг 1: загрузка состояния.** При первом открытии и по кнопке «Обновить» фоновый поток делает
  `load_skins` и `detect_state` по каждому герою, затем `HashCache::save`. Пока он работает, окно пишет «Считаю…».
  Проблемы из `load_skins` уходят в журнал.
- [ ] **Шаг 2: раскладка по спецификации.**
  - Слева герои: `hero_title`, по алфавиту.
  - Справа карточки выбранного героя: «По умолчанию» без картинки, дальше скины. На карточке превью шириной
    240 px и `title`.
  - Текущая карточка отмечена «● сейчас».
  - При `Modified` сверху плашка «Файлы героя изменены не через переключатель».
  - Внизу строка статуса. В заголовке крестик.
  - Превью через `stb_image` → `ID3D11Texture2D` + SRV, грузятся один раз. Если превью нет, пишется название.
- [ ] **Шаг 3: применение.**
  - Клик по карточке запускает `apply_choice` в фоновом потоке. Карточки неактивны, статус «Применяю…».
  - По завершении статус — `message`, состояния героя пересчитываются.
  - Клик по текущей карточке ничего не делает.
  - Каждое применение и результат идут в журнал.
- [ ] **Шаг 4.** Пустая или отсутствующая `Skins/`: окно пишет «Скинов пока нет — положите папки скинов в Skins
  рядом с игрой». Игра работает.
- [ ] **Шаг 5: клавиша из `settings.json`.** Проверка на Маке: `{"hotkey": "F9"}` → окно открывается по F9, а по
  F7 не открывается.
- [ ] **Шаг 6 (только если ворота нашли такие пакеты).** Если выбор меняет пакет, который по записи в gate-файле
  обновляется только после перезапуска, статус дописывает: «Часть скина ({что}) появится после перезапуска игры».
- [ ] **Шаг 7: проверка на этом Маке.** Перед ней `install_switcher.sh` из задачи 6, шаги 1–2.
  - Пройти пункты 1–3 и 5 из «Готово, когда» спецификации.
  - После каждого шага состояние сверяет команда: она сравнивает `shasum -a 256` пяти пакетов в
    `$GAME/Asset/` с `original_sha256`/`result_sha256` из `dist/Skins/*/skin.json`. Ожидаемое:
    - после «По умолчанию» все пакеты оригинальные;
    - после «Кровавый кристалл» все пакеты = его `result_sha256`;
    - после «Кровавый кристалл, тёмный» `CHAR_Tremor_A.xxx` = его результат.
  - Результат записать в gate-файл, раздел «Итоговая проверка».

---

### Задача 6: установка на этот Мак и архив для друзей

**Файлы:**
- Создать: `install_switcher.sh`, `make_dist.sh`, `dist_files/README.txt`, `dist_files/mac-pixelport-setup.command`

**Интерфейсы:**
- Берёт: `switcher/build/MKXSkins.asi`, `dist/Skins/*`, `backup/*.xxx`.
- Даёт: установленный переключатель на этом Маке и `dist/MKXSkins-<ГГГГММДД>.zip`.

- [ ] **Шаг 1: `install_switcher.sh`.**
  - Отказывается, если запущен `MK10.exe`.
  - `make -C switcher`, копирует `.asi` в `$GAME/Binaries/Retail/`.
  - Копирует папки из `dist/Skins/` в `$GAME/Skins/`.
  - Заполняет `$GAME/Skins/_originals/` файлами `backup/*.xxx`, но только теми, чей SHA-256 равен
    `original_sha256` хотя бы одного скина. Существующие копии не перезаписываются.
  - Идемпотентно ставит `HKCU\Software\Wine\AppDefaults\MK10.exe\DllOverrides` `dinput8=native,builtin`
    командой Wine с окружением из общих ограничений.
  - Печатает итог по-русски.
- [ ] **Шаг 2: запуск и проверка.** Запустить скрипт дважды: второй запуск ничего не меняет. `wine reg query`
  показывает настройку. В `_originals/` пять файлов.
- [ ] **Шаг 3: `mac-pixelport-setup.command`.**
  - Ищет префикс и рантайм Pixel Port по стандартным путям.
  - Ставит ту же настройку Wine.
  - Сообщает по-русски, что сделано или чего не нашлось.
  - Ничего не копирует: файлы друг распаковывает сам.
- [ ] **Шаг 4: `README.txt` по-русски.**
  - Куда распаковать: Steam → игра → Управление → Просмотреть локальные файлы. Если `dinput8.dll` уже есть, оставить свой.
  - Для Мака: сначала запустить `mac-pixelport-setup.command`. Для других портов — какую настройку `dinput8`
    включить вручную.
  - F7 в главном меню. Как добавить скин: папку в `Skins/`.
  - «По умолчанию».
  - В онлайне скин видите только вы.
  - Проверка целостности в Steam возвращает оригиналы.
  - Как удалить: сначала «По умолчанию» у всех героев, потом удалить `MKXSkins.asi` и `Skins/`.
- [ ] **Шаг 5: `make_dist.sh`** собирает zip с раскладкой как в корне игры:
  - `Binaries/Retail/MKXSkins.asi`;
  - `Binaries/Retail/dinput8.dll` — тот же официальный загрузчик, что в задаче 1;
  - `Skins/<скины>`;
  - `README.txt`, `mac-pixelport-setup.command`.

  Проверка: `unzip -l` показывает именно это, `_originals` и журнала нет.
- [ ] **Шаг 6: друг.** Отправить архив. Друг ставит его, переключает скин Тремора между боями и присылает
  `Skins/switcher.log` и скриншот. Это пункт 6 «Готово, когда». Записать в gate-файл.

---

### Задача 5б: геймпад (дополнение к дизайну от 2026-12-04)

**Файлы:** создать `switcher/core/pad.{h,cpp}`, `switcher/core/pad_test.cpp`, `switcher/win/xinput_hook.{h,cpp}`;
изменить `switcher/win/overlay.cpp`, `switcher/win/ui.cpp`, `switcher/win/dllmain.cpp`, `switcher/Makefile`
(`-DIMGUI_IMPL_WIN32_DISABLE_GAMEPAD`: бэкенд ImGui не читает xinput1_4 сам, всё идёт из одного места).

**Интерфейсы:**

```cpp
struct PadFrame { uint16_t buttons; uint8_t left_trigger, right_trigger; int16_t lx, ly, rx, ry; };
PadFrame merge_pads(const std::vector<PadFrame>& connected);
bool pad_neutral(const PadFrame& pad);
class PadToggle { public: struct Result { bool visible; bool block_game; };
                  Result update(const PadFrame& pad, bool visible); };
bool install_xinput_hook();                 // xinput9_1_0!XInputGetState
std::vector<PadFrame> read_pads();          // через исходную функцию, только подключённые
void set_game_pad_blocked(bool blocked);
```

- [ ] Тесты `pad_test.cpp`: L3+R3 переключает один раз на нажатие; одна L3 — нет; B закрывает открытое и не
  открывает закрытое; блокировка держится после закрытия, пока есть кнопка, курок или стик вне мёртвой зоны;
  дрожание стика в мёртвой зоне не мешает; `merge_pads` — «или» кнопок, максимум курков, стик с большим отклонением.
- [ ] Реализация, `make test`.
- [ ] Оверлей: каждый кадр `read_pads` → `PadToggle`; пока окно открыто, кнопки и стики идут в ImGui
  (`NavEnableGamepad`, `HasGamepad`); курсор мыши скрыт после ввода с геймпада, виден после движения мыши.
- [ ] Окно: дочерние окна с `NavFlattened`; рамка фокуса на карточке; при открытии фокус на текущем скине;
  подсказка по последнему вводу.
- [ ] Проверка на Маке вместе с шагом 7 Задачи 5: открыть L3+R3, выбрать скин крестовиной и A, закрыть B —
  меню игры за это время не сдвинулось.
