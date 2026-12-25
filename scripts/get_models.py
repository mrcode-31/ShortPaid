"""Download the six models the app uses from this repository's releases into models/ (about 460 MB). Needs only Python."""
import hashlib, pathlib, tarfile, tempfile, urllib.request

URL = "https://github.com/Pratyakshshm/ShortPaid/releases/download/models-v2/shortpaid-models-v2.tar.gz"
SHA256 = "eb52bab89d6f8bdc0e1f627a15289264d2693d721fd0616eea66bd119c408414"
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
