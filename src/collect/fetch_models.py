"""Download every agent in config/models.yaml at its pinned revision into $HF_HOME.

Usage: python -m src.collect.fetch_models [--only AGENT_ID ...]
"""
import argparse, os, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("HF_HOME", str(ROOT / "hf_cache"))
import yaml
from huggingface_hub import snapshot_download

def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    for ag in yaml.safe_load(open(ROOT / "config/models.yaml"))["agents"]:
        if a.only and ag["agent_id"] not in a.only: continue
        t = time.time()
        p = snapshot_download(ag["repo"], revision=ag["revision"])
        print(f"{ag['agent_id']}: {p} ({time.time()-t:.0f}s)", flush=True)

if __name__ == "__main__":
    main()
