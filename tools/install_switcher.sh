#!/bin/bash
# Ставит переключатель скинов в игру на этом Маке (PixelPort). Повторный запуск ничего не меняет.
set -euo pipefail
cd "$(dirname "$0")"

PP="$HOME/Library/Application Support/PixelPort/GameData"
PREFIX="$PP/prefixes/free-steam"
WINE="$PP/runtimes/mgp-wine/bin/wine"
GAME="$PREFIX/drive_c/Program Files (x86)/Steam/steamapps/common/MK10"
KEY='HKCU\Software\Wine\AppDefaults\MK10.exe\DllOverrides'

if pgrep -f 'MK10\.exe' >/dev/null; then
    echo "Игра запущена — закройте Mortal Kombat XL и запустите установку снова." >&2
    exit 1
fi
[ -d "$GAME/Asset" ] || { echo "Не нашёл игру: $GAME" >&2; exit 1; }

make -s -C switcher all
if cmp -s switcher/build/MKXSkins.asi "$GAME/Binaries/Retail/MKXSkins.asi"; then
    echo "Дополнение: уже стоит эта версия"
else
    cp switcher/build/MKXSkins.asi "$GAME/Binaries/Retail/MKXSkins.asi"
    echo "Дополнение: установлено в Binaries/Retail"
fi

# Те же комплекты, что в архиве для друзей (make_dist.sh).
MENUS=(../heroes/tremor/build/kit/menu ../heroes/raiden/build/kit/menu)
for menu in "${MENUS[@]}"; do
    ls "$menu"/*/skin.json >/dev/null 2>&1 || { echo "Нет $menu: сначала соберите комплекты (heroes/tremor/tremor_kit.py, heroes/raiden/raiden_kit.py)" >&2; exit 1; }
done
mkdir -p "$GAME/Skins/_originals"
changed=
for menu in "${MENUS[@]}"; do
    for dir in "$menu"/*/; do
        id=$(basename "$dir")
        # Пробные пункты (-test- в id) ставят по одному и только по просьбе: docs/skin-pitfalls.md, раздел 10.
        case "$id" in _*|*-test-*) continue ;; esac
        [ -f "$dir/skin.json" ] || continue
        # --delete: картинки снятых с комплекта предметов не остаются в его папке.
        if [ -n "$(rsync -a --delete --itemize-changes "$dir" "$GAME/Skins/$id/")" ]; then changed=1; fi
    done
done
[ -n "$changed" ] && echo "Скины: обновлены" || echo "Скины: без изменений"
# До комплектов каждая расцветка набора стояла своей папкой. Вместе с комплектом она видна в окне лишней вкладкой.
for old in "$GAME/Skins"/{tremor,raiden}-*set1; do
    [ -d "$old" ] && echo "Старый пункт $(basename "$old"): его заменил комплект, папку можно убрать"
done

# В _originals попадают только настоящие оригиналы: хеш совпадает с original_sha256 хотя бы одного скина.
python3 - "$GAME/Skins" backup <<'PY'
import glob, hashlib, json, os, shutil, sys
skins, backup = sys.argv[1], sys.argv[2]
known = {}
for meta in glob.glob(os.path.join(skins, '*', 'skin.json')):
    skin = json.load(open(meta, encoding='utf-8'))
    for name, p in skin.get('files', skin.get('packages', {})).items():
        known.setdefault(name, set()).add(p['original_sha256'])
copied = kept = 0
for name, hashes in sorted(known.items()):
    src, dst = os.path.join(backup, name), os.path.join(skins, '_originals', name)
    if os.path.exists(dst):
        kept += 1
        continue
    if not os.path.exists(src):
        print(f'Оригиналы: нет {name} в backup/')
        continue
    h = hashlib.sha256(open(src, 'rb').read()).hexdigest()
    if h not in hashes:
        print(f'Оригиналы: {name} в backup/ не совпадает со скинами, пропускаю')
        continue
    shutil.copyfile(src, dst + '.tmp')
    os.replace(dst + '.tmp', dst)
    copied += 1
print(f'Оригиналы: скопировано {copied}, уже были {kept}')
PY

export WINEPREFIX="$PREFIX" DYLD_FALLBACK_LIBRARY_PATH="$PP/runtimes/mgp-wine/lib" WINEMSYNC=1 WINEDEBUG=-all
if "$WINE" reg query "$KEY" /v dinput8 2>/dev/null | grep -q 'native,builtin'; then
    echo "Настройка Wine dinput8: уже включена"
else
    "$WINE" reg add "$KEY" /v dinput8 /d native,builtin /f >/dev/null
    echo "Настройка Wine dinput8: включена"
fi
echo "Готово. В главном меню игры нажмите F7."
