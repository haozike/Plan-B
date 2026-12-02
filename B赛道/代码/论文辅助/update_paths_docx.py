"""Update the two directory references in the existing Word draft.

Run with the bundled Python runtime after moving B赛道 into its current
layout. The original draft is retained under 研究记录/论文辅助/制作过程.
"""
from pathlib import Path
from zipfile import ZipFile
import os
import shutil


B_ROOT = Path(__file__).resolve().parents[2]
DOCX = B_ROOT / "论文" / "B赛道论文底稿.docx"
BACKUP = B_ROOT / "研究记录" / "论文辅助" / "制作过程" / "B赛道论文底稿_目录整理前.docx"
TMP = DOCX.with_suffix(".paths.tmp")
REPLACEMENTS = {
    "赛道B初赛/附件": "B赛道/原始数据/附件",
    "B赛道/结果/01_数据整理": "B赛道/处理后数据/01_数据整理",
}


def main() -> None:
    with ZipFile(DOCX, "r") as source:
        current = source.read("word/document.xml").decode("utf-8")
    if all(current.count(old) == 0 and current.count(new) == 1 for old, new in REPLACEMENTS.items()):
        print("Directory references already current:", DOCX)
        return
    if not BACKUP.exists():
        shutil.copy2(DOCX, BACKUP)
    with ZipFile(DOCX, "r") as source, ZipFile(TMP, "w") as output:
        for item in source.infolist():
            content = source.read(item.filename)
            if item.filename == "word/document.xml":
                xml = content.decode("utf-8")
                for old, new in REPLACEMENTS.items():
                    if xml.count(old) != 1:
                        raise ValueError(f"Expected exactly one old path: {old}")
                    xml = xml.replace(old, new)
                content = xml.encode("utf-8")
            output.writestr(item, content)
    os.replace(TMP, DOCX)
    with ZipFile(DOCX) as result:
        xml = result.read("word/document.xml").decode("utf-8")
        assert all(new in xml and old not in xml for old, new in REPLACEMENTS.items())
    print("Updated two directory references:", DOCX)


if __name__ == "__main__":
    main()
