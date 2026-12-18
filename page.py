"""The duel as one self-contained HTML page (open it straight from the folder, no server needed)."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def html(res, title="Thought Machine duel"):
    css = open(os.path.join(HERE, "web", "style.css"), encoding="utf-8").read()
    js = open(os.path.join(HERE, "web", "duel.js"), encoding="utf-8").read()
    data = json.dumps(res, ensure_ascii=False).replace("</", "<\\/")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title><style>{css}</style></head>
<body><header><h1>{title}</h1><span class="meta">every way of thinking the same tasks through, every forward pass counted</span></header>
<main id="duel"></main>
<script>{js}</script>
<script>const R = {data}; document.getElementById("duel").innerHTML = renderDuel(R);</script>
</body></html>"""


def write(res, path):
    with open(path, "w", encoding="utf-8") as f:
        f.write(html(res))
