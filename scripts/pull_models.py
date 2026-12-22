"""Fetch model weights from the official `ai/` namespace on Docker Hub (OCI artifacts).

    python pull_models.py ai/qwen3:0.6b-safetensors models/qwen3-0.6b
"""
import hashlib, json, pathlib, shutil, sys, urllib.request

REG = "https://registry-1.docker.io/v2"


def get(url, token, accept="*/*"):
    req = urllib.request.Request(url, headers={"Accept": accept})
    req.add_unredirected_header("Authorization", f"Bearer {token}")
    return urllib.request.urlopen(req)


def pull(ref, out):
    repo, tag = ref.split(":")
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    auth = f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{repo}:pull"
    token = json.load(urllib.request.urlopen(auth))["token"]
    accept = "application/vnd.oci.image.manifest.v1+json,application/vnd.docker.distribution.manifest.v2+json"
    man = json.load(get(f"{REG}/{repo}/manifests/{tag}", token, accept))
    for i, layer in enumerate(man["layers"]):
        name = (layer.get("annotations") or {}).get("org.cncf.model.filepath")
        kind = layer["mediaType"].rsplit(".", 1)[-1]
        name = pathlib.Path(name or f"layer{i}.{kind}").name
        print(name, layer["mediaType"], f"{layer['size']/1e6:.0f} MB", flush=True)
        dest = out / name
        h = hashlib.sha256()
        with get(f"{REG}/{repo}/blobs/{layer['digest']}", token) as r, open(dest, "wb") as f:
            while chunk := r.read(1 << 20):
                h.update(chunk)
                f.write(chunk)
        if "sha256:" + h.hexdigest() != layer["digest"]:
            raise SystemExit(f"checksum mismatch for {name}")


if __name__ == "__main__":
    pull(sys.argv[1], sys.argv[2])
