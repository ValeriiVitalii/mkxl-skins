#!/bin/bash
# Downloads pinned third-party sources into this folder. Already present ones are kept, so a rerun changes nothing.
# stb and crypto-algorithms have no release tags: the commit is resolved once and written to VERSIONS.txt,
# later runs reuse it.
set -euo pipefail
cd "$(dirname "$0")"

IMGUI=v1.91.5
MINHOOK=v1.3.3
JSON=v3.11.3
DOCTEST=v2.4.11
ASI_LOADER=v9.7.1

pinned() {  # pinned <name>: the commit recorded for <name> in VERSIONS.txt, resolved from GitHub on first use
    local name=$1 repo=$2 sha
    sha=$(grep -s "^$name " VERSIONS.txt | awk '{print $2}' || true)
    if [ -z "$sha" ]; then
        sha=$(curl -fsSL "https://api.github.com/repos/$repo/commits/master" | /usr/bin/python3 -c 'import json,sys; print(json.load(sys.stdin)["sha"])')
    fi
    echo "$sha"
}

fetch_tar() {  # fetch_tar <dir> <url>
    [ -d "$1" ] && return
    mkdir -p "$1.part"
    curl -fsSL "$2" | tar -xz -C "$1.part" --strip-components 1
    mv "$1.part" "$1"
}

fetch_file() {  # fetch_file <path> <url>
    [ -f "$1" ] && return
    mkdir -p "$(dirname "$1")"
    curl -fsSL -o "$1.part" "$2"
    mv "$1.part" "$1"
}

STB=$(pinned stb nothings/stb)
SHA=$(pinned crypto-algorithms B-Con/crypto-algorithms)

fetch_tar imgui "https://github.com/ocornut/imgui/archive/refs/tags/$IMGUI.tar.gz"
fetch_tar minhook "https://github.com/TsudaKageyu/minhook/archive/refs/tags/$MINHOOK.tar.gz"
fetch_file nlohmann/json.hpp "https://github.com/nlohmann/json/releases/download/$JSON/json.hpp"
fetch_file doctest/doctest.h "https://raw.githubusercontent.com/doctest/doctest/$DOCTEST/doctest/doctest.h"
fetch_file stb/stb_image.h "https://raw.githubusercontent.com/nothings/stb/$STB/stb_image.h"
fetch_file sha256/sha256.c "https://raw.githubusercontent.com/B-Con/crypto-algorithms/$SHA/sha256.c"
fetch_file sha256/sha256.h "https://raw.githubusercontent.com/B-Con/crypto-algorithms/$SHA/sha256.h"
if [ ! -f asi-loader/dinput8.dll ]; then
    mkdir -p asi-loader
    curl -fsSL -o asi-loader/loader.zip \
        "https://github.com/ThirteenAG/Ultimate-ASI-Loader/releases/download/$ASI_LOADER/Ultimate-ASI-Loader_x64.zip"
    unzip -o -q asi-loader/loader.zip -d asi-loader
    rm asi-loader/loader.zip
fi

cat > VERSIONS.txt <<EOF
imgui $IMGUI
minhook $MINHOOK
nlohmann-json $JSON
doctest $DOCTEST
stb $STB
crypto-algorithms $SHA
ultimate-asi-loader $ASI_LOADER
EOF
echo "third_party ready"
