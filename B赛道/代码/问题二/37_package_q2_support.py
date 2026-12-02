"""Package the verified Problem 2 section and compact audit artifacts.

The archive is for team review; raw source data remain in the competition workspace.
"""
from __future__ import annotations

import csv
import hashlib
import io
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / "提交整理" / "问题二"
ARCHIVE = DEST / "问题二_支撑材料_20261026_v2.zip"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    files = [ROOT / "论文" / "LaTeX论文" / "sections" / "problem2.tex"]
    files += sorted((ROOT / "论文" / "LaTeX论文" / "images").glob("q2_*.png"))
    files += sorted((ROOT / "代码" / "问题二").glob("*.py"))
    data = ROOT / "处理后数据" / "问题二"
    exact_results = (
        "静态条件基线_运行结果.json",
        "固定网格静态条件边界敏感性.json",
        "HydroRIVERS源区口岸拓扑核验.json",
        "ERA5近源灾前降水同季节背景.json",
        "事件前水热证据对齐.json",
        "KKN波形覆盖与幅值审计.json",
        "TPCSM事件前降水窗口.json",
        "GFS候选源区全网格时间线.json",
        "分机制证据筛查_阈值敏感性.json",
        "问题二降水时空敏感性.json",
        "组员阈值参数复核.json",
        "问题二近源正积温交叉检查.json",
        "问题二物理情景比值.json",
    )
    files += [data / name for name in exact_results]
    files += sorted(data.glob("论文表_问题二*.csv"))
    notes = ROOT / "研究记录" / "问题二"
    files += [notes / "问题二复现与验收.md", notes / "阶段十九_触发评估模型情景比值.md"]
    files = sorted(set(files), key=lambda p: str(p.relative_to(ROOT)))
    missing = [str(path) for path in files if not path.is_file()]
    if missing or not files:
        raise FileNotFoundError(missing)

    manifest = io.StringIO(newline="")
    writer = csv.writer(manifest)
    writer.writerow(("relative_path", "bytes", "sha256"))
    for path in files:
        writer.writerow((path.relative_to(ROOT).as_posix(), path.stat().st_size, sha256(path)))
    readme = (
        "问题二内部复核支撑包（2026-10-26）\n"
        "正文源文件：论文/LaTeX论文/sections/problem2.tex。\n"
        "计算结果、脚本、中文图件与 SHA-256 清单见包内相应路径。\n"
        "本包不含大体积原始遥感、气象和地理数据，也不包含正式提交 PDF；\n"
        "复算原始数据步骤请在完整比赛目录按研究记录/问题二/问题二复现与验收.md 运行。\n"
        "情景比值是案例条件评估，不是已率定的预警概率。\n"
    )
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST / "文件校验清单.csv").write_text(manifest.getvalue(), encoding="utf-8-sig")
    (DEST / "README.md").write_text(readme, encoding="utf-8")
    if ARCHIVE.exists():
        raise FileExistsError(f"Preserving existing package: {ARCHIVE}")
    with zipfile.ZipFile(ARCHIVE, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        archive.writestr("README.md", readme)
        archive.writestr("文件校验清单.csv", manifest.getvalue().encode("utf-8-sig"))
        for path in files:
            archive.write(path, path.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(ARCHIVE) as archive:
        bad = archive.testzip()
        if bad:
            raise ValueError(f"Archive CRC failed: {bad}")
        if len(archive.namelist()) != len(files) + 2:
            raise ValueError("Archive member count mismatch")
    print(f"package={ARCHIVE}")
    print(f"files={len(files)} bytes={ARCHIVE.stat().st_size}")


if __name__ == "__main__":
    main()
