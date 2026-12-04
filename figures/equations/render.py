"""Render README equations with LaTeX's Computer Modern mathematics.

Run: python figures/equations/render.py
Requires: latex, dvisvgm, amsmath, amssymb, bm, and standalone.
Temporary LaTeX files stay outside the repository. SVG glyphs are paths, so
viewers do not need the fonts installed. Both themes have transparent backgrounds.
"""
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parent
COLORS = {"light": "#1f2328", "dark": "#f0f3f6"}
# A 12-point math font is displayed at approximately 18 CSS pixels.
PIXELS_PER_BP = 1.5
PREAMBLE = r"""\documentclass[12pt,border=3pt]{standalone}
\usepackage{amsmath,amssymb,bm}
\DeclareMathSizes{12}{12}{9}{7}
\begin{document}
$\displaystyle
"""


def main():
    for executable in ("latex", "dvisvgm"):
        if shutil.which(executable) is None:
            raise SystemExit(f"Required executable not found: {executable}")
    for source in sorted((ROOT / "source").glob("*.tex")):
        with tempfile.TemporaryDirectory(prefix="readme-equations-") as tmp:
            tmp = Path(tmp)
            (tmp / "equation.tex").write_text(
                PREAMBLE + source.read_text().strip() + "\n$\n\\end{document}\n"
            )
            subprocess.run(
                ["latex", "-no-shell-escape", "-interaction=nonstopmode",
                 "-halt-on-error", "equation.tex"],
                cwd=tmp, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            )
            subprocess.run(
                ["dvisvgm", "--no-fonts", "--exact", "--bbox=3",
                 "--output=equation.svg", "equation.dvi"],
                cwd=tmp, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            )
            svg = (tmp / "equation.svg").read_text()
        # dvisvgm may emit glyph definitions in different orders across runs.
        svg = re.sub(
            r"<defs>\n(.*?)</defs>",
            lambda match: "<defs>\n" + "\n".join(sorted(match[1].strip().splitlines())) + "\n</defs>",
            svg, flags=re.S,
        )
        bounds = ET.fromstring(svg).attrib["viewBox"].split()
        width = round(float(bounds[2]) * PIXELS_PER_BP)
        height = round(float(bounds[3]) * PIXELS_PER_BP)
        svg = re.sub(r"(<svg\b[^>]*\s)width='[^']+'", rf"\g<1>width='{width}px'", svg, count=1)
        svg = re.sub(r"(<svg\b[^>]*\s)height='[^']+'", rf"\g<1>height='{height}px'", svg, count=1)
        for theme, color in COLORS.items():
            themed = svg.replace("<g id='page1'", f"<g fill='{color}' id='page1'", 1)
            if themed == svg:
                raise RuntimeError("Could not find the equation's SVG page group")
            (ROOT / f"{source.stem}-{theme}.svg").write_text(themed)
        print(f"{source.stem}: {width} x {height}px")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.stdout.decode(errors="replace")) from error
