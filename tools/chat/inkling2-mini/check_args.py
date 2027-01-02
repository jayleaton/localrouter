#!/usr/bin/env python3
"""Holds a LocalRouter tool's server argv to the one the recipe renders (standard library only):
    python3 -I check_args.py CONFIG SERVE_JSON [--tool ID]
CONFIG: a daemon config ("-": stdin) with the tool ID (default Inkling-2-Mini). SERVE_JSON: what fetch.sh saved from
`recipe serve PROFILE ENGINE MODEL --dry-run` (ROOT/serve-mac.json, ROOT/serve-spark-mia-lane.json).

The binary, `serve` and the model (the config's {weights} filled in) must be the recipe's, and every flag after them the
recipe's, with the same values in the same order, except for these, which the daemon owns:
  --name {id}                  the recipe's served name; the daemon passes its tool id
  --port {port}                the recipe's port; the daemon picks a free one
  --host 127.0.0.1             added: the server listens on loopback only
  --prompt-cache-disk ABSPATH  the recipe's is relative to the directory `recipe serve` runs from
Paths compare by realpath. Every variable the recipe's launch sets must be in the tool's options.env with its value.
Exit 0 and one line when they agree; exit 1 and one line per difference."""

import json
import os
import sys

OWNED = ("--name", "--port", "--host", "--prompt-cache-disk")


class Fail(Exception):
    pass


def flags(args, where):
    """[(flag, value or None)] of args, each --flag followed by its value unless the next is a flag."""
    out, i = [], 0
    while i < len(args):
        a = args[i]
        if not a.startswith("--"):
            raise Fail(f"{where}: {a!r} is not a flag")
        if i + 1 < len(args) and not args[i + 1].startswith("--"):
            out.append((a, args[i + 1]))
            i += 2
        else:
            out.append((a, None))
            i += 1
    return out


def same(a, b):
    if a == b:
        return True
    return bool(a and b and os.path.isabs(a) and os.path.isabs(b) and os.path.realpath(a) == os.path.realpath(b))


def check(tool, launch):
    if launch.get("kind") == "subframe":
        return check_subframe(tool, launch)
    problems = []
    argv = (tool.get("options") or {}).get("server")
    if not isinstance(argv, list) or len(argv) < 3 or not all(isinstance(a, str) for a in argv):
        raise Fail(f"tool {tool.get('id')}: options.server must be an array of at least 3 strings")
    weights = tool.get("weights") or ""
    argv = [a.replace("{weights}", weights) for a in argv]
    want = launch.get("argv") or []
    if len(want) < 3:
        raise Fail("SERVE_JSON's argv has no binary, serve and model")
    for i, what in enumerate(("binary", "command", "model")):
        if not same(argv[i], want[i]):
            problems.append(f"the {what} is {argv[i]}, the recipe's {want[i]}")
    have, rec = flags(argv[3:], "the config"), flags(want[3:], "the recipe")
    mine = {f: v for f, v in have if f in OWNED}
    theirs = {f: v for f, v in rec if f in OWNED}
    for f in OWNED:
        if sum(1 for g, _ in have if g == f) > 1:
            problems.append(f"the config passes {f} more than once")
    if mine.get("--name") != "{id}":
        problems.append(f"--name is {mine.get('--name')!r}, not {{id}} (the recipe's {theirs.get('--name')!r})")
    if mine.get("--port") != "{port}":
        problems.append(f"--port is {mine.get('--port')!r}, not {{port}}")
    if "--host" in mine and mine["--host"] != "127.0.0.1":
        problems.append(f"--host is {mine['--host']!r}: only 127.0.0.1 may be added")
    if "--host" in theirs:
        problems.append(f"the recipe passes --host {theirs['--host']}; check_args.py has no rule for it")
    if "--prompt-cache-disk" in theirs:
        d = mine.get("--prompt-cache-disk")
        r = theirs["--prompt-cache-disk"]
        if not d or not os.path.isabs(d) or (os.path.isabs(r) and not same(d, r)):
            problems.append(f"--prompt-cache-disk is {d!r}, the recipe's {r!r}: it must be an absolute path"
                            + ("" if not os.path.isabs(r) else f" equal to {r}"))
    elif "--prompt-cache-disk" in mine:
        problems.append("the config passes --prompt-cache-disk, which the recipe does not")
    rest = [p for p in have if p[0] not in OWNED]
    rest_want = [p for p in rec if p[0] not in OWNED]
    if len(rest) != len(rest_want) or not all(a[0] == b[0] and (a[1] is None) == (b[1] is None) and
                                              (a[1] is None or same(a[1], b[1])) for a, b in zip(rest, rest_want)):
        fmt = lambda ps: " ".join(f if v is None else f"{f} {v}" for f, v in ps)  # noqa: E731
        problems.append(f"the flags differ:\n    config: {fmt(rest)}\n    recipe: {fmt(rest_want)}")
    env = (tool.get("options") or {}).get("env") or {}
    for k, v in (launch.get("env") or {}).items():
        if env.get(k) != v:
            problems.append(f"options.env.{k} is {env.get(k)!r}, the recipe's launch sets {v!r}")
    return problems, len(rest)


SUBFRAME_OWNED = ("--port", "--host", "--model-name")
SUBFRAME_STRING_FLAGS = {
    "profile": "--profile", "core": "--core", "model": "--model", "tokenizer": "--tokenizer",
    "think_tags": "--think-tags", "aux_dir": "--aux-dir", "spill_dir": "--spill-dir",
    "core_options_json": "--core-options-json", "drafter": "--drafter", "spec_mode": "--spec-mode",
    "comm_transport": "--comm-transport",
}
SUBFRAME_INT_FLAGS = {
    "max_batch_size": "--max-batch-size", "max_context_tokens": "--max-context-tokens",
    "device": "--device", "pp": "--pp", "ep": "--ep",
}
SUBFRAME_BOOL_FLAGS = {
    "deterministic": "--deterministic", "allow_reload": "--allow-reload",
    "allow_teacher_force": "--allow-teacher-force",
}


def substitute(value, tool):
    return value.replace("{weights}", tool.get("weights") or "").replace("{id}", tool.get("id") or "")


def adapter_flags(tool):
    """The flags the daemon's subframe engine builds from the tool's options (manifest, host, port and model-name excluded)."""
    opts = tool.get("options") or {}
    out = []
    for key, flag in SUBFRAME_STRING_FLAGS.items():
        v = opts.get(key)
        if isinstance(v, str) and v:
            out.append((flag, substitute(v, tool)))
    for key, flag in SUBFRAME_INT_FLAGS.items():
        v = opts.get(key)
        if isinstance(v, int) and v > 0:
            out.append((flag, str(v)))
    devices = opts.get("devices")
    if isinstance(devices, list) and devices:
        out.append(("--devices", ",".join(str(d) for d in devices)))
    for key, flag in SUBFRAME_BOOL_FLAGS.items():
        if opts.get(key) is True:
            out.append((flag, None))
    if opts.get("prefix_cache") is False:
        out.append(("--no-prefix-cache", None))
    extra = opts.get("args")
    if isinstance(extra, list):
        for f, v in flags([substitute(a, tool) for a in extra], "the config's args"):
            out.append((f, v))
    return out


def check_subframe_engine(tool, launch):
    """The Mac SubFrame engine adapter: the tool's options must build the recipe's serve argv."""
    problems = []
    opts = tool.get("options") or {}
    argv = launch.get("argv") or []
    if len(argv) < 2 or not all(isinstance(a, str) for a in argv):
        raise Fail("SERVE_JSON's argv has no binary and serve")
    bin_path = opts.get("bin") or "subframe"
    if not same(bin_path, argv[0]):
        problems.append(f"the binary is {bin_path}, the recipe's {argv[0]}")
    if argv[1] != "serve":
        problems.append(f"the command is {argv[1]!r}, not 'serve'")
    rec = flags(argv[2:], "the recipe")
    owned = {f: v for f, v in rec if f in SUBFRAME_OWNED}
    if "--host" in owned:
        problems.append(f"the recipe passes --host {owned['--host']}; check_args.py has no rule for it")
    if owned.get("--model-name") != tool.get("id"):
        problems.append(f"the recipe's --model-name is {owned.get('--model-name')!r}, the tool's id {tool.get('id')!r}")
    rec_rest = [(f, v) for f, v in rec if f not in SUBFRAME_OWNED and f != "--manifest"]
    have = adapter_flags(tool)

    def grouped(pairs):
        out = {}
        for f, v in pairs:
            out.setdefault(f, []).append(v)
        return out

    a, b = grouped(have), grouped(rec_rest)
    for f in sorted(set(a) | set(b)):
        av, bv = a.get(f, []), b.get(f, [])
        if len(av) != len(bv) or not all(same(x, y) for x, y in zip(av, bv)):
            problems.append(f"the flag {f} differs: config {av}, recipe {bv}")
    env = opts.get("env") or {}
    for k, v in (launch.get("env") or {}).items():
        if env.get(k) != v:
            problems.append(f"options.env.{k} is {env.get(k)!r}, the recipe's launch sets {v!r}")
    return problems, len(rec_rest)


def check_subframe(tool, launch):
    """The Mac SubFrame core launch: binary serve --core ... --model ... --drafter ... (all flags)."""
    if tool.get("engine") == "subframe":
        return check_subframe_engine(tool, launch)
    problems = []
    argv = (tool.get("options") or {}).get("server")
    if not isinstance(argv, list) or len(argv) < 2 or not all(isinstance(a, str) for a in argv):
        raise Fail(f"tool {tool.get('id')}: options.server must be an array of at least 2 strings")
    weights = tool.get("weights") or ""
    argv = [a.replace("{weights}", weights) for a in argv]
    want = launch.get("argv") or []
    if len(want) < 2:
        raise Fail("SERVE_JSON's argv has no binary and serve")
    for i, what in enumerate(("binary", "command")):
        if not same(argv[i], want[i]):
            problems.append(f"the {what} is {argv[i]}, the recipe's {want[i]}")
    have, rec = flags(argv[2:], "the config"), flags(want[2:], "the recipe")
    mine = {f: v for f, v in have if f in SUBFRAME_OWNED}
    theirs = {f: v for f, v in rec if f in SUBFRAME_OWNED}
    for f in SUBFRAME_OWNED:
        if sum(1 for g, _ in have if g == f) > 1:
            problems.append(f"the config passes {f} more than once")
    if mine.get("--model-name") != "{id}":
        problems.append(f"--model-name is {mine.get('--model-name')!r}, not {{id}} (the recipe's {theirs.get('--model-name')!r})")
    if mine.get("--port") != "{port}":
        problems.append(f"--port is {mine.get('--port')!r}, not {{port}}")
    if "--host" in mine and mine["--host"] != "127.0.0.1":
        problems.append(f"--host is {mine['--host']!r}: only 127.0.0.1 may be added")
    if "--host" in theirs:
        problems.append(f"the recipe passes --host {theirs['--host']}; check_args.py has no rule for it")
    rest = [p for p in have if p[0] not in SUBFRAME_OWNED]
    rest_want = [p for p in rec if p[0] not in SUBFRAME_OWNED]
    if len(rest) != len(rest_want) or not all(a[0] == b[0] and (a[1] is None) == (b[1] is None) and
                                              (a[1] is None or same(a[1], b[1])) for a, b in zip(rest, rest_want)):
        fmt = lambda ps: " ".join(f if v is None else f"{f} {v}" for f, v in ps)  # noqa: E731
        problems.append(f"the flags differ:\n    config: {fmt(rest)}\n    recipe: {fmt(rest_want)}")
    env = (tool.get("options") or {}).get("env") or {}
    for k, v in (launch.get("env") or {}).items():
        if env.get(k) != v:
            problems.append(f"options.env.{k} is {env.get(k)!r}, the recipe's launch sets {v!r}")
    return problems, len(rest)


def main(argv):
    args, tool_id = list(argv), "Inkling-2-Mini"
    if "--tool" in args:
        i = args.index("--tool")
        if i + 1 >= len(args):
            print(__doc__, file=sys.stderr)
            return 2
        tool_id = args[i + 1]
        del args[i:i + 2]
    if len(args) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    try:
        cfg = json.load(sys.stdin) if args[0] == "-" else json.load(open(args[0]))
        with open(args[1]) as f:
            launches = json.load(f)
        if not isinstance(launches, list) or len(launches) != 1:
            raise Fail(f"{args[1]} has {len(launches) if isinstance(launches, list) else 'no'} launches, not one")
        tool = next((t for t in cfg.get("tools") or [] if t.get("id") == tool_id), None)
        if tool is None:
            raise Fail(f"{args[0]} has no tool {tool_id!r}")
        problems, n = check(tool, launches[0])
    except (OSError, ValueError, Fail) as e:
        print(f"check_args: {e}", file=sys.stderr)
        return 1
    if problems:
        for p in problems:
            print(f"check_args: {tool_id}: {p}", file=sys.stderr)
        print(f"check_args: {tool_id}'s server argv is not the recipe's ({args[1]})", file=sys.stderr)
        return 1
    print(f"check_args: {tool_id}'s server argv is the recipe's ({args[1]}: the binary, the model and {n} flags)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
