"""Download the all-MiniLM-L6-v2 encoder (about 90 MB) into models/minilm."""
import io, pathlib, tarfile, urllib.request
URL = "https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz"
out = pathlib.Path(__file__).resolve().parent.parent / "models/minilm"
out.mkdir(parents=True, exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(urllib.request.urlopen(URL).read())) as t:
    for m in t.getmembers():
        if m.isfile():
            (out / pathlib.Path(m.name).name).write_bytes(t.extractfile(m).read())
print("saved to", out)
