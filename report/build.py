"""Build report/report.pdf (and report.html) from report/report.md.

    .venv/bin/python report/build.py

Needs `markdown` and `weasyprint` (see requirements.txt).
"""

from __future__ import annotations

import re
from pathlib import Path

import markdown
from weasyprint import HTML

HERE = Path(__file__).resolve().parent

CSS = """
@page { size: A4; margin: 20mm 18mm 20mm 18mm;
        @bottom-center { content: counter(page) " / " counter(pages); font-size: 9pt; color: #777; } }
body { font-family: "DejaVu Serif", Georgia, serif; font-size: 10.5pt; line-height: 1.42; color: #1a1a1a; }
header { text-align: center; margin-bottom: 18pt; }
header h1 { font-size: 20pt; margin: 0 0 4pt; }
header .sub { font-size: 11pt; color: #444; }
header .meta { font-size: 10pt; color: #555; margin-top: 6pt; }
h2 { font-family: "DejaVu Sans", Helvetica, sans-serif; font-size: 13.5pt; margin: 18pt 0 6pt;
     border-bottom: 1px solid #ccc; padding-bottom: 2pt; break-after: avoid; }
h3 { font-family: "DejaVu Sans", Helvetica, sans-serif; font-size: 11pt; margin: 12pt 0 4pt; break-after: avoid; }
p { margin: 0 0 6pt; text-align: justify; }
ul, ol { margin: 0 0 6pt; padding-left: 18pt; }
li { margin-bottom: 2pt; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 10pt; font-size: 8.6pt;
        font-family: "DejaVu Sans", Helvetica, sans-serif; break-inside: avoid; }
th, td { border-bottom: 1px solid #ddd; padding: 3pt 5pt; text-align: left; vertical-align: top; }
th { background: #f1f3f5; border-bottom: 1.5px solid #999; }
code { font-family: "DejaVu Sans Mono", monospace; font-size: 8.8pt; background: #f4f4f4; padding: 0 2pt; }
pre { background: #f6f7f8; border: 1px solid #e2e2e2; padding: 6pt 8pt; font-size: 8.4pt;
      white-space: pre-wrap; break-inside: avoid; }
pre code { background: none; padding: 0; }
figure { margin: 8pt 0 12pt; text-align: center; break-inside: avoid; }
figure img { max-width: 100%; max-height: 95mm; }
figcaption { font-size: 9pt; color: #444; margin-top: 3pt; text-align: center; }
a { color: #1a5fb4; text-decoration: none; }
"""


def front_matter(text: str) -> tuple[dict[str, str], str]:
    m = re.match(r"---\n(.*?)\n---\n", text, re.S)
    if not m:
        return {}, text
    meta = dict(re.findall(r'^(\w+):\s*"?(.*?)"?$', m.group(1), re.M))
    return meta, text[m.end():]


def figures(html: str) -> str:
    """Turn paragraphs holding a single image into numbered <figure>s with captions."""
    n = 0

    def repl(m: re.Match) -> str:
        nonlocal n
        n += 1
        src, alt = m.group("src"), m.group("alt")
        cap = alt if re.match(r"^E\d", alt) else f"Figure {n}. {alt}"
        return f'<figure><img src="{src}" alt="{alt}"><figcaption>{cap}</figcaption></figure>'

    return re.sub(r'<p><img alt="(?P<alt>[^"]*)" src="(?P<src>[^"]*)"\s*/?></p>', repl, html)


def main() -> None:
    meta, body = front_matter((HERE / "report.md").read_text())
    html_body = figures(markdown.markdown(body, extensions=["tables", "fenced_code"]))
    head = (f'<header><h1>{meta.get("title", "")}</h1><div class="sub">{meta.get("subtitle", "")}</div>'
            f'<div class="meta">{meta.get("author", "")} · {meta.get("date", "")}</div></header>')
    doc = (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{meta.get("title", "")}</title>'
           f"<style>{CSS}</style></head><body>{head}{html_body}</body></html>")
    (HERE / "report.html").write_text(doc)
    HTML(string=doc, base_url=str(HERE)).write_pdf(HERE / "report.pdf")
    print(f"wrote {HERE / 'report.pdf'}")


if __name__ == "__main__":
    main()
