"""Render code excerpts and terminal output as PNGs for the report.

Usage: python -m pytest -v | grep -E "PASSED|FAILED|passed" > /tmp/pytest.txt
       (API running) save a /predict response to /tmp/api.txt
       python tools/render_code_screenshots.py
"""
import re
from pathlib import Path

from pygments import highlight
from pygments.formatters import ImageFormatter
from pygments.lexers import PythonLexer, TextLexer

R = Path(__file__).resolve().parents[1]
OUT = R / "reports/figures"


def block(path, start, end):
    lines = (R / path).read_text().splitlines()
    i = next(k for k, l in enumerate(lines) if re.search(start, l))
    j = next(k for k in range(i + 1, len(lines)) if re.search(end, lines[k]))
    return "\n".join(lines[i:j]).rstrip(), i + 1


def render(code, name, lexer=PythonLexer(), start=1, numbers=True):
    fmt = ImageFormatter(font_name="DejaVu Sans Mono", font_size=15, line_numbers=numbers,
                         line_number_start=start, style="friendly", line_pad=3,
                         line_number_bg="#f3f3f3", line_number_fg="#999999", image_pad=14)
    (OUT / name).write_bytes(highlight(code, lexer, fmt))


c, s = block("src/data/clean.py", r"^def add_track_record", r"^def _key")
render(c, "code_track_record.png", start=s)
c, s = block("src/models/train.py", r"^def select", r"^def six_class_accuracy")
render(c, "code_select.png", start=s)
c, s = block("src/evaluation/metrics.py", r"^def triage_metrics", r"^def bootstrap_ci")
render(c, "code_metrics.png", start=s)
c, s = block("tests/test_data.py", r"^def test_track_record_never", r"^def test_eval_splits")
render(c, "code_test_leakage.png", start=s)
c, s = block("api/main.py", r"^@app.post\(\"/predict\"\)", r"^@app.post\(\"/triage\"\)")
render(c, "code_api.png", start=s)
for src, name in [("/tmp/pytest.txt", "terminal_pytest.png"), ("/tmp/api.txt", "terminal_api.png")]:
    if Path(src).exists():
        render(Path(src).read_text().rstrip(), name, TextLexer(), numbers=False)
print("ok")
