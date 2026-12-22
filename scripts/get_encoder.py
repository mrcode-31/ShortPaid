"""Download the two public models the app uses: the MiniLM encoder and the reranker (about 180 MB)."""
import io, pathlib, tarfile, urllib.request
MODELS = pathlib.Path(__file__).resolve().parent.parent / "models"
ENCODER = "https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz"
RERANKER = "https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/resolve/main/"
(MODELS / "minilm").mkdir(parents=True, exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(urllib.request.urlopen(ENCODER).read())) as t:
    for m in t.getmembers():
        if m.isfile():
            (MODELS / "minilm" / pathlib.Path(m.name).name).write_bytes(t.extractfile(m).read())
(MODELS / "reranker").mkdir(exist_ok=True)
for f in ("onnx/model.onnx", "tokenizer.json"):
    (MODELS / "reranker" / pathlib.Path(f).name).write_bytes(urllib.request.urlopen(RERANKER + f).read())
print("saved to", MODELS)
