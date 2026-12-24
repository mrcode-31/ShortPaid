"""Download the five models the app uses from this repository's releases into models/ (about 460 MB). Needs only Python."""
import hashlib, pathlib, tarfile, tempfile, urllib.request

URL = "https://github.com/Pratyakshshm/ShortPaid/releases/download/models-v1/shortpaid-models.tar"
SHA256 = "bd2efa0f187e0c5de651e986e6eddc09e6dff7645f74d3531ec61137cc0f8fe3"
MODELS = pathlib.Path(__file__).resolve().parent.parent / "models"

with tempfile.TemporaryFile() as f:
    h = hashlib.sha256()
    with urllib.request.urlopen(URL) as r:
        while chunk := r.read(1 << 20):
            h.update(chunk)
            f.write(chunk)
    if h.hexdigest() != SHA256:
        raise SystemExit("The download is damaged or incomplete. Run this again.")
    f.seek(0)
    MODELS.mkdir(exist_ok=True)
    with tarfile.open(fileobj=f) as t:
        t.extractall(MODELS, filter="data")
print("saved to", MODELS)
