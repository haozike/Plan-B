"""Restore binary NetCDF files whose LF bytes were expanded to CRLF.

The source files are preserved. Output is placed beside them with an .nc suffix.
"""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2] / "外部数据" / "问题2"
CHUNK = 32 * 1024 * 1024


def repair(path: Path) -> None:
    output = path.with_name(path.name + ".nc")
    converted = 0
    bare_lf = 0
    tail = b""
    with path.open("rb") as source, output.open("wb") as target:
        while block := source.read(CHUNK):
            block = tail + block
            if block.endswith(b"\r"):
                block, tail = block[:-1], b"\r"
            else:
                tail = b""
            count = block.count(b"\r\n")
            converted += count
            bare_lf += block.count(b"\n") - count
            target.write(block.replace(b"\r\n", b"\n"))
        if tail:
            target.write(tail)
    print(
        path.name,
        "source_bytes=", path.stat().st_size,
        "restored_bytes=", output.stat().st_size,
        "converted=", converted,
        "bare_LF=", bare_lf,
        "output=", output,
    )


if __name__ == "__main__":
    for source_path in sorted(ROOT.glob("wrfout_d0?_2026-08-25_00_00_00")):
        repair(source_path)
