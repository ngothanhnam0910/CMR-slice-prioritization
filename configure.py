#!/usr/bin/env python3
"""Replace the @PLACEHOLDER@ paths in every script of this folder by your own locations.

usage: python configure.py paths.cfg            # edit the files in place
       python configure.py paths.cfg --out DIR   # write a configured copy to DIR

paths.cfg holds KEY=/absolute/path lines (see paths.example.cfg). Run once before using the scripts.
"""
import os, shutil, sys

KEYS = ["OUT_DIR", "CODE_DIR", "NNUNET_DATA", "NNUNET_REPO", "MEDNEXT_DATA", "PAPER_DIR", "MNMS1_DIR", "MNMS2_DIR", "ACDC_DIR"]
TEXT = (".py", ".sh", ".md", ".txt", ".cfg")


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    cfg = {}
    for line in open(sys.argv[1]):
        line = line.strip()
        if line and not line.startswith("#"):
            k, v = line.split("=", 1)
            cfg[k.strip()] = v.strip().rstrip("/")
    missing = [k for k in KEYS if k not in cfg]
    if missing:
        sys.exit(f"missing keys in {sys.argv[1]}: {missing}")
    here = os.path.dirname(os.path.abspath(__file__))
    root = here
    if "--out" in sys.argv:
        root = os.path.abspath(sys.argv[sys.argv.index("--out") + 1])
        shutil.copytree(here, root, dirs_exist_ok=True)
    n = 0
    for d, _, files in os.walk(root):
        for f in files:
            if not f.endswith(TEXT) or f in ("configure.py", "paths.example.cfg", "README.md"):
                continue
            p = os.path.join(d, f)
            s = open(p, encoding="utf-8").read()
            t = s
            for k in KEYS:
                t = t.replace(f"@{k}@", cfg[k])
            if t != s:
                open(p, "w", encoding="utf-8").write(t)
                n += 1
    print(f"configured {n} files in {root}")


if __name__ == "__main__":
    main()
