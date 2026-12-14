#!/bin/bash
# Архив для друзей с Windows: дополнение, загрузчик ASI, скины Тремора и Рейдена и инструкция. Результат — dist/MKXSkins.zip.
# Внутри архива папка MK10 повторяет папку игры: её содержимое перетаскивается в игру как есть.
set -euo pipefail
cd "$(dirname "$0")"

OUT=dist/MKXSkins.zip
# Расцветку без набора выбрать нельзя, поэтому в меню только пункты наборов: у Тремора их собирает
# heroes/tremor/research/real-skin/druza_skins.py, у Рейдена — heroes/raiden/set1_skins.py. Расцветки сами в меню
# не идут: они сырьё для этих пунктов. Источники те же, что в install_switcher.sh.
SKIN_SOURCES=(../heroes/tremor/research/real-skin/build/druza-skins/menu ../heroes/raiden/build/set1-skins/menu)

make -s -C switcher all

STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT
RETAIL="$STAGE/MK10/Binaries/Retail"
mkdir -p "$RETAIL" "$STAGE/MK10/Skins"
cp switcher/build/MKXSkins.asi switcher/third_party/asi-loader/dinput8.dll "$RETAIL/"

for src in "${SKIN_SOURCES[@]}"; do
    [ -d "$src" ] || { echo "Нет $src: сначала соберите пункты наборов" >&2; exit 1; }
    for dir in "$src"/*/; do
        id=$(basename "$dir")
        case "$id" in _*|*-test-*) continue ;; esac
        [ -f "$dir/skin.json" ] || continue
        [ -e "$STAGE/MK10/Skins/$id" ] && { echo "Скин $id есть в двух местах" >&2; exit 1; }
        cp -R "${dir%/}" "$STAGE/MK10/Skins/$id"
    done
done

python3 - "$STAGE/MK10/Skins" <<'PY'
import glob, json, os, sys
skins = sys.argv[1]
for meta_path in sorted(glob.glob(os.path.join(skins, '*', 'skin.json'))):
    d = os.path.dirname(meta_path)
    meta = json.load(open(meta_path, encoding='utf-8'))
    missing = [e['patch'] for e in meta['packages'].values() if not os.path.isfile(os.path.join(d, e['patch']))]
    if missing:
        sys.exit(f'{os.path.basename(d)}: нет {", ".join(missing)}')
    # без превью окно пишет «Нет картинки», скин при этом ставится
    shots = ('preview_both.jpg', 'preview.jpg')
    note = '' if any(os.path.isfile(os.path.join(d, n)) for n in shots) else '  (без превью)'
    print(f'  {meta["id"]}: {meta["title"]}{note}')
PY

# Блокнот Windows: UTF-8 с BOM и переводы строк CRLF.
for f in README.txt THIRD-PARTY-LICENSES.txt; do
    { printf '\xef\xbb\xbf'; sed $'s/$/\r/' "dist_files/$f"; } > "$STAGE/$f"
done

rm -f "$OUT"
(cd "$STAGE" && zip -r -X -q "$OLDPWD/$OUT" README.txt THIRD-PARTY-LICENSES.txt MK10 -x '*.DS_Store')
echo "Готово: $OUT ($(du -h "$OUT" | cut -f1))"
