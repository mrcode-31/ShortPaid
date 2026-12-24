"""The Docker image copies its files one by one, so a new model or folder is easy to leave out."""
import re
from pathlib import Path

from shortpaid import minilm

ROOT = Path(__file__).resolve().parent.parent


def test_the_image_has_every_model_the_code_loads():
    copied = set(re.findall(r"^COPY models/(\w+)/ ", (ROOT / "Dockerfile").read_text(), re.M))
    used = {m for f in (ROOT / "shortpaid").glob("*.py") for m in re.findall(r'"(\w+)(?:"\)? */ *"|/)model\.onnx"|MODELS / "(\w+)"', f.read_text()) for m in m if m}
    assert used - {"model"} == copied == set(minilm.NEEDED)
    ignored = [x for x in (ROOT / ".dockerignore").read_text().split() if x.startswith("models/")]
    assert not [m for m in copied for x in ignored if Path(f"models/{m}").match(x)]


def test_missing_models_are_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(minilm, "MODELS", tmp_path)
    assert minilm.missing() == list(minilm.NEEDED)
