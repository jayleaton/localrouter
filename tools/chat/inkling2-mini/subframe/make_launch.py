#!/usr/bin/env python3
"""Writes the Mac SubFrame launch JSON that check_args.py holds the daemon config to.

    make_launch.py OUT SUBFRAME_BIN CORE MODEL DRAFTER_DIR
"""
import json
import sys


def main(argv):
    if len(argv) != 5:
        print(__doc__, file=sys.stderr)
        return 2
    out, binary, core, model, drafter = argv
    launch = [{
        "kind": "subframe",
        "argv": [
            binary, "serve",
            "--core", core,
            "--model", model,
            "--drafter", drafter,
            "--spec-mode", "draft",
            "--port", "8888",
            "--model-name", "Inkling-2-Mini",
            "--max-batch-size", "8",
            "--max-context-tokens", "131072",
            "--prefill-chunk-cold", "256",
            "--prefill-chunk-mixed", "16",
            "--tokenizer", model,
            "--deterministic",
        ],
        "env": {},
    }]
    with open(out, "w") as f:
        json.dump(launch, f, indent=1)
        f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
