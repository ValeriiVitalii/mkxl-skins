#!/bin/bash
# Архив для друзей с Windows: дополнение, загрузчик ASI, скины Тремора и Рейдена и инструкция. Результат — dist/MKXSkins.zip.
# Внутри архива папка MK10 повторяет папку игры: её содержимое перетаскивается в игру как есть.
set -euo pipefail
cd "$(dirname "$0")"

OUT=dist/MKXSkins.zip
# Комплекты собирают heroes/tremor/tremor_kit.py и heroes/raiden/raiden_kit.py. Источники те же, что в
# install_switcher.sh.
SKIN_SOURCES=(../heroes/tremor/build/kit/menu ../heroes/raiden/build/kit/menu)

make -s -C switcher all

STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT
RETAIL="$STAGE/MK10/Binaries/Retail"
mkdir -p "$RETAIL" "$STAGE/MK10/Skins"
cp switcher/build/MKXSkins.asi switcher/third_party/asi-loader/dinput8.dll "$RETAIL/"

for src in "${SKIN_SOURCES[@]}"; do
    ls "$src"/*/skin.json >/dev/null 2>&1 || { echo "Нет $src: сначала соберите комплекты (tremor_kit.py, raiden_kit.py)" >&2; exit 1; }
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
    name = os.path.basename(d)
    if meta['format'] != 2:
        sys.exit(f'{name}: не комплект (формат {meta["format"]})')
    end = max(sum(r['patch']) for f in meta['files'].values() for r in f['results'])
    if os.path.getsize(os.path.join(d, meta['data'])) != end:
        sys.exit(f'{name}: {meta["data"]} не той длины, что записана в skin.json')

    def files(x):
        if isinstance(x, dict):
            yield from ([x['file']] if 'file' in x else [f for v in x.values() for f in files(v)])
    if 'art' not in meta:
        sys.exit(f'{name}: нет картинок для окна')
    missing = [f for f in files(meta['art']) if not os.path.isfile(os.path.join(d, f))]
    if missing:
        sys.exit(f'{name}: нет {", ".join(missing)}')
    items = ', '.join(f'{s["title"]} ({len(s["items"])})' for s in meta['sets'])
    print(f'  {name}: {meta["title"]}, наборы: {items}, расцветок {len(meta["palettes"])}, сочетаний {len(meta["builds"])}')
PY

# Блокнот Windows: UTF-8 с BOM и переводы строк CRLF.
for f in README.txt THIRD-PARTY-LICENSES.txt; do
    { printf '\xef\xbb\xbf'; sed $'s/$/\r/' "dist_files/$f"; } > "$STAGE/$f"
done

rm -f "$OUT"
(cd "$STAGE" && zip -r -X -q "$OLDPWD/$OUT" README.txt THIRD-PARTY-LICENSES.txt MK10 -x '*.DS_Store')
echo "Готово: $OUT ($(du -h "$OUT" | cut -f1))"
