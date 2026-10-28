#!/usr/bin/env python3
"""Small deterministic worker used by manager contract tests."""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-json", required=True)
    parser.add_argument("--artifact")
    parser.add_argument("--sleep", type=float, default=0.0)
    parser.add_argument("--fail", action="store_true")
    parser.add_argument("--sequence", nargs="+", default=[])
    args = parser.parse_args()
    time.sleep(args.sleep)
    if args.fail:
        print("intentional failure", file=sys.stderr)
        return 7

    artifact = Path(args.artifact) if args.artifact else None
    if artifact:
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_bytes(b"fake-artifact")
    payload = {
        "status": "success",
        "interpreter": sys.executable,
        "cwd": os.getcwd(),
        "sequences": args.sequence,
        "artifact": (
            {
                "path": str(artifact),
                "bytes": artifact.stat().st_size,
                "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
            }
            if artifact
            else None
        ),
    }
    result_path = Path(args.result_json)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(payload) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
