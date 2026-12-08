"""Build the GitHub Pages site from src/page.html (the same source that is published as the Claude artifact).

src/page.html has no <html>/<head>/<body>: everything above the line '<!-- /head -->' goes into <head>, the rest into
<body>. Output: index.html next to this script; assets/ is referenced with relative paths.
    python3 build.py
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = (HERE / "src" / "page.html").read_text()
head, body = src.split("<!-- /head -->", 1)
out = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<style>body{{margin:0}}[hidden]{{display:none!important}}img{{max-width:100%}}</style>
{head.strip()}
</head>
<body>
{body.strip()}
</body>
</html>
"""
(HERE / "index.html").write_text(out)
print("wrote", HERE / "index.html", len(out), "bytes")
