"""Render the demo policy Markdown (demos/*/source_text/*.md) to PDF in demos/*/docs/.
Needs reportlab (pip install reportlab). Only used to (re)create the demo documents;
the generated PDFs are already committed."""
from __future__ import annotations

import re
import sys
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

ROOT = Path(__file__).resolve().parent.parent


def render(md_path: Path, pdf_path: Path) -> None:
    styles = getSampleStyleSheet()
    story = []
    for block in re.split(r"\n\s*\n", md_path.read_text(encoding="utf-8")):
        block = block.strip()
        if block.startswith("# "):
            story.append(Paragraph(block[2:], styles["Title"]))
        elif block.startswith("## "):
            story.append(Paragraph(block[3:], styles["Heading2"]))
        elif block.startswith("- ") or "\n- " in block:
            for line in block.splitlines():
                style = styles["Normal"] if not line.startswith("- ") else styles["Bullet"]
                story.append(Paragraph(line[2:] if line.startswith("- ") else line, style))
        else:
            story.append(Paragraph(block.replace("\n", " "), styles["BodyText"]))
        story.append(Spacer(1, 0.25 * cm))
    SimpleDocTemplate(str(pdf_path), pagesize=A4, title=md_path.stem, author="Bluewake Shipping (synthetic)",
                      leftMargin=2 * cm, rightMargin=2 * cm).build(story)


def main() -> int:
    targets = {"source_text": "docs", "source_text_v2": "docs_v2_for_regression"}
    for src in sorted((ROOT / "demos").glob("*/source_text*/*.md")):
        out = src.parent.parent / targets[src.parent.name] / (src.stem + ".pdf")
        out.parent.mkdir(exist_ok=True)
        render(src, out)
        print(f"wrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
