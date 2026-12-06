"""Build report/final_report.html and report/final_report.pdf from final_report.md.

Run from the repository root:
    python report/build_report.py

Needs: pip install markdown pypdf   and Google Chrome or Microsoft Edge (for the PDF).
Images are embedded in the HTML, so final_report.html is a single self-contained file.
"""
from __future__ import annotations

import base64
import html
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import markdown
from pypdf import PdfReader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "docs"))
from build_docs import find_browser  # noqa: E402  (same browser lookup as the P1 documents)

MD, CSS = HERE / "final_report.md", HERE / "report.css"
OUT_HTML, OUT_PDF = HERE / "final_report.html", HERE / "final_report.pdf"
IMAGE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)(\{width=(\d+)%\})?(\n\n(\*\*Figure [^\n]+))?")


def front_matter(text: str) -> tuple[dict, str]:
    meta = {}
    if text.startswith("---"):
        head, text = text[3:].split("\n---", 1)
        for line in head.strip().splitlines():
            key, _, value = line.partition(":")
            meta[key.strip()] = value.strip().strip('"')
    return meta, text


def embed_images(text: str) -> str:
    def repl(m: re.Match) -> str:
        alt, src, width = m.group(1), m.group(2), m.group(4) or "100"
        path = (HERE / src).resolve()
        if not path.exists():
            sys.exit(f"Image not found: {src}")
        data = base64.b64encode(path.read_bytes()).decode()
        caption = ""
        if m.group(6):  # keep the "**Figure N.** ..." paragraph on the same page as its image
            inner = markdown.markdown(m.group(6))[3:-4]  # strip <p>...</p>
            caption = f"<figcaption>{inner}</figcaption>"
        return (f'<figure><img alt="{html.escape(alt)}" style="width:{width}%" '
                f'src="data:image/png;base64,{data}">{caption}</figure>')
    return IMAGE.sub(repl, text)


def main() -> None:
    meta, body = front_matter(MD.read_text(encoding="utf-8"))
    body_html = markdown.markdown(embed_images(body), extensions=["tables", "sane_lists"])
    header = (f'<header><h1 class="title">{meta.get("title", "")}</h1>'
              f'<p class="subtitle">{meta.get("subtitle", "")}</p>'
              f'<p class="author">{meta.get("author", "")}</p><p class="date">{meta.get("date", "")}</p></header>')
    page = (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{meta.get("title", "Report")}</title>'
            f'<style>{CSS.read_text(encoding="utf-8")}</style></head><body>{header}{body_html}</body></html>')
    OUT_HTML.write_text(page, encoding="utf-8")
    print(f"wrote {OUT_HTML.relative_to(HERE.parent)} ({OUT_HTML.stat().st_size:,} bytes)")

    if OUT_PDF.exists():
        OUT_PDF.unlink()
    with tempfile.TemporaryDirectory() as profile:
        cmd = [find_browser(), "--headless", "--disable-gpu", f"--user-data-dir={profile}",
               "--no-pdf-header-footer", f"--print-to-pdf={OUT_PDF}", OUT_HTML.as_uri()]
        import os
        if os.name == "posix" and os.geteuid() == 0:
            cmd.insert(1, "--no-sandbox")
        subprocess.run(cmd, capture_output=True, timeout=180)
    if not OUT_PDF.exists():
        sys.exit("Browser did not write the PDF; open final_report.html in Chrome and print to PDF.")
    pages = len(PdfReader(str(OUT_PDF)).pages)
    print(f"wrote {OUT_PDF.relative_to(HERE.parent)} ({pages} pages)")
    leftovers = [w for w in ("[Add", "TODO", "TBD") if w in body]
    print("RESULT:", "PASS" if not leftovers else f"CHECK - placeholder text left: {leftovers}")


if __name__ == "__main__":
    main()
