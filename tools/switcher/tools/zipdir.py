"""Pack a folder into a zip that Windows Explorer opens with Cyrillic names intact.

Info-ZIP on macOS does not set the UTF-8 name flag, so Explorer decodes the names as CP866; zipfile sets it."""
import sys
import zipfile
from pathlib import Path

src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.unlink(missing_ok=True)
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for f in sorted(src.rglob("*")):
        if f.is_file():
            z.write(f, f.relative_to(src).as_posix())
