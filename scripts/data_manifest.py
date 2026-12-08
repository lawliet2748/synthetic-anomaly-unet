"""File list + checksums of data/ so a second machine can verify its copy.

  python scripts/data_manifest.py                # write data_manifest.json (goes into git)
  python scripts/data_manifest.py --check        # compare local data/ with data_manifest.json

Covered: data/raw, data/annotations, data/assets (every file) and the archives / weights in
data/external (zip, tar.gz, pth, instances json). Extracted external datasets are skipped (they
are re-created from their archives) and data/cache is skipped (derived, rebuilt automatically).
The manifest carries a `digest` (sha256 over all entries) that training runs record in summary.json.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FULL = ["raw", "annotations", "assets"]
EXTERNAL_KEEP = (".zip", ".gz", ".tar", ".pth", ".json")
MANIFEST = ROOT / "data_manifest.json"


def sha256(p, buf=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(buf):
            h.update(chunk)
    return h.hexdigest()


def collect():
    files = []
    for d in FULL:
        files += [p for p in (DATA / d).rglob("*") if p.is_file() and p.name != ".gitkeep"]
    ext = DATA / "external"
    if ext.exists():
        files += [p for p in ext.rglob("*") if p.is_file() and p.name.endswith(EXTERNAL_KEEP)]
    return sorted(set(files))


def build():
    entries = {}
    for i, p in enumerate(collect(), 1):
        entries[p.relative_to(ROOT).as_posix()] = dict(size=p.stat().st_size, sha256=sha256(p))
        if i % 2000 == 0:
            print(f"  {i} files hashed", flush=True)
    digest = hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()
    return dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), n_files=len(entries),
                total_bytes=sum(e["size"] for e in entries.values()), digest=digest, files=entries)


def manifest_digest():
    """Digest recorded in data_manifest.json (None if missing); used by scripts/train.py."""
    if not MANIFEST.exists():
        return None
    return json.loads(MANIFEST.read_text(encoding="utf-8")).get("digest")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if not args.check:
        m = build()
        MANIFEST.write_text(json.dumps(m, indent=0, sort_keys=True), encoding="utf-8")
        print(f"{m['n_files']} files, {m['total_bytes'] / 1e9:.2f} GB, digest {m['digest'][:16]} -> {MANIFEST}")
        return
    ref = json.loads(MANIFEST.read_text(encoding="utf-8"))
    local = {p.relative_to(ROOT).as_posix(): p for p in collect()}
    missing = sorted(set(ref["files"]) - set(local))
    extra = sorted(set(local) - set(ref["files"]))
    differ = [k for k in sorted(set(ref["files"]) & set(local))
              if local[k].stat().st_size != ref["files"][k]["size"] or sha256(local[k]) != ref["files"][k]["sha256"]]
    print(f"manifest {ref['created']} ({ref['n_files']} files, digest {ref['digest'][:16]})")
    for name, lst in (("missing", missing), ("extra", extra), ("different", differ)):
        print(f"{name}: {len(lst)}" + "".join(f"\n  {x}" for x in lst[:20]) + ("\n  ..." if len(lst) > 20 else ""))
    sys.exit(0 if not (missing or extra or differ) else 1)


if __name__ == "__main__":
    main()
