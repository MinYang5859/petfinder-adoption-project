"""Rebuild the P1-revision PDFs and the diagram PNGs from their HTML sources.

Run from the repository root:
    python docs/build_docs.py

Needs Google Chrome or Microsoft Edge, and pypdf (pip install pypdf).
Outputs:
    docs/p1_revision/topic_examples.pdf
    docs/p1_revision/infographic.pdf  and  infographic.png
    docs/p1_revision/p1_revision_topic_examples_and_infographic.pdf  (combined P1 package)
    figures/final_pipeline.png
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from pypdf import PdfReader, PdfWriter

ROOT = Path(__file__).resolve().parents[1]
P1 = ROOT / "docs" / "p1_revision"
PIPELINE_HTML = ROOT / "docs" / "diagrams" / "pipeline.html"

BROWSER_CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "google-chrome", "chromium", "chromium-browser",
]


def find_browser() -> str:
    for c in BROWSER_CANDIDATES:
        path = c if os.path.isabs(c) else shutil.which(c)
        if path and Path(path).exists():
            return path
    sys.exit("Chrome or Edge not found. Install one, or print the HTML files to PDF by hand.")


def run_browser(browser: str, profile: str, args: list[str], html: Path, out: Path) -> None:
    if not html.exists():
        sys.exit(f"Missing source file: {html.relative_to(ROOT)}")
    if out.exists():
        out.unlink()  # never leave an old file that looks up to date
    cmd = [browser, "--headless", "--disable-gpu", f"--user-data-dir={profile}", *args, html.as_uri()]
    if os.name == "posix" and hasattr(os, "geteuid") and os.geteuid() == 0:
        cmd.insert(1, "--no-sandbox")
    subprocess.run(cmd, check=False, capture_output=True, timeout=120)
    if not out.exists() or out.stat().st_size == 0:
        sys.exit(f"Browser did not write {out.relative_to(ROOT)}")
    print(f"  wrote {out.relative_to(ROOT)} ({out.stat().st_size:,} bytes)")


def main() -> None:
    browser = find_browser()
    print(f"Browser: {browser}")
    with tempfile.TemporaryDirectory() as profile:
        topic_pdf, info_pdf = P1 / "topic_examples.pdf", P1 / "infographic.pdf"
        run_browser(browser, profile, ["--no-pdf-header-footer", f"--print-to-pdf={topic_pdf}"],
                    P1 / "topic_examples.html", topic_pdf)
        run_browser(browser, profile, ["--no-pdf-header-footer", f"--print-to-pdf={info_pdf}"],
                    P1 / "infographic.html", info_pdf)
        run_browser(browser, profile, ["--hide-scrollbars", "--window-size=816,1056",
                                       f"--screenshot={P1 / 'infographic.png'}"],
                    P1 / "infographic.html", P1 / "infographic.png")
        pipeline_png = ROOT / "figures" / "final_pipeline.png"
        run_browser(browser, profile, ["--hide-scrollbars", "--force-device-scale-factor=2",
                                       "--window-size=1400,560", f"--screenshot={pipeline_png}"],
                    PIPELINE_HTML, pipeline_png)

    combined = P1 / "p1_revision_topic_examples_and_infographic.pdf"
    writer = PdfWriter()
    for part in (topic_pdf, info_pdf):
        writer.append(str(part))
    with open(combined, "wb") as f:
        writer.write(f)

    pages = [len(PdfReader(str(p)).pages) for p in (topic_pdf, info_pdf, combined)]
    first_page = PdfReader(str(combined)).pages[0].extract_text()
    print(f"\nPages: topic examples {pages[0]}, infographic {pages[1]}, combined {pages[2]}")
    print("First line of topic table:", next((l for l in first_page.splitlines() if "rescue" in l), "(not found)"))
    ok = pages == [1, 1, 2]
    print("RESULT:", "PASS - each source is one page" if ok else "CHECK - a page overflowed; shorten the text")


if __name__ == "__main__":
    main()
