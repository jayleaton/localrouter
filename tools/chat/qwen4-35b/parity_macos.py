#!/usr/bin/env python3
"""Feature parity of two Mac chat tools through LocalRouter: the same real requests to each, with the requests and
replies kept as evidence, then a matrix. Functional checks only, no evals. Standard library only.

    python3 -I parity_macos.py run --bin LOCALROUTER --config CONFIG --tool ID --out OUT [--port 8191] --images DIR
    python3 -I parity_macos.py matrix --out OUT --tools ID ID

run     starts `LOCALROUTER serve` with the one tool from CONFIG (keep_loaded off, pairing required, a token from its
        own `pair token`, data under OUT/ID/data, PORT on 127.0.0.1), loads it, sends every case below and writes
        OUT/ID/<case>.json (the request, with image data shortened, the status, the reply's parsed fields, TTFT, the
        state and an excerpt) beside the raw reply (<case>.json.raw / .sse), then stops the daemon. One model at a time:
        wrap it in the host's GPU lock. DIR holds parity_images.swift's PNGs.
matrix  OUT/matrix.md: one row per case, each tool's state (works / missing / broken, or honoured / ignored /
        refused for a sampling field) and excerpt.

States: works, the feature does what was asked; missing, the server refused it (4xx) or ignores it; broken, it was
accepted but the reply is wrong. A sampling field is honoured when changing only that field (seed and temperature
fixed) changes a reply that is otherwise reproducible, which the same-seed and unknown-field controls check.
"""

import argparse
import base64
import http.client
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import qualify_lib as ql  # noqa: E402
from bench_macos import document, mcp_call, request  # noqa: E402

GIB = 1 << 30
OFF = {"chat_template_kwargs": {"enable_thinking": False}}
TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "The current weather in a city.",
                                      "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                                                     "required": ["city"]}}},
    {"type": "function", "function": {"name": "get_time", "description": "The current local time in a city.",
                                      "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                                                     "required": ["city"]}}},
]
SCHEMA = {"type": "object", "properties": {"city": {"type": "string"}, "country": {"type": "string"},
                                           "population_millions": {"type": "number"}},
          "required": ["city", "country", "population_millions"], "additionalProperties": False}
STORY = "Write one imaginative sentence about a lighthouse."


class Run:
    def __init__(self, port, tool, out, images):
        self.port, self.tool, self.out, self.images = port, tool, out, images

    def image(self, name):
        with open(os.path.join(self.images, name), "rb") as f:
            return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(f.read()).decode()}}

    def save(self, case, body, rec, state, excerpt):
        short = json.loads(json.dumps(body), object_hook=lambda o: {
            k: (v[:48] + f"...({len(v)} chars)" if isinstance(v, str) and v.startswith("data:image") else v)
            for k, v in o.items()})
        for m in short.get("messages") or []:  # long documents too
            if isinstance(m.get("content"), str) and len(m["content"]) > 600:
                m["content"] = m["content"][:300] + f"...({len(m['content'])} chars)"
        doc = {"case": case, "tool": self.tool, "request": short, "state": state, "excerpt": excerpt, "reply": rec}
        ql.write_json(os.path.join(self.out, f"{case}.json"), doc)
        print(f"{case}: {state}: {excerpt[:160]}", flush=True)
        return doc

    def chat(self, case, body, stream=True):
        body = dict(body, model=self.tool)
        if stream:
            body["stream"] = True
            body.setdefault("stream_options", {"include_usage": True})
        raw = os.path.join(self.out, f"{case}.{'sse' if stream else 'json.raw'}")
        rec = ql.chat(self.port, body, 900, raw)
        return body, rec

    def refused(self, rec):
        return rec.get("status") is not None and 400 <= rec["status"] < 500

    def check(self, case, body, rec, ok, what):
        """works when ok(rec); missing when the server refused it; broken otherwise."""
        if rec.get("error") and self.refused(rec):
            return self.save(case, body, rec, "missing", f"HTTP {rec['status']}: {rec['error'][9:200]}")
        if rec.get("error"):
            return self.save(case, body, rec, "broken", rec["error"][:200])
        good = ok(rec)
        return self.save(case, body, rec, "works" if good else "broken", what(rec))


def text(rec):
    return (rec.get("content") or "").strip()


def norm(s):
    return re.sub(r"[^A-Z0-9]", "", s.upper())


def say(rec):
    t = f"TTFT {rec.get('ttft_s')} s; " if rec.get("ttft_s") is not None else ""
    r = rec.get("reasoning_content") or ""
    return f"{t}content {text(rec)[:100]!r}" + (f"; reasoning {len(r)} chars" if r else "")


def images(r):
    one = [r.image("one.png"), {"type": "text", "text": "What text is in this image? Reply with the text only."}]
    b, rec = r.chat("img_one", dict(OFF, messages=[{"role": "user", "content": one}], temperature=0, max_tokens=32))
    r.check("img_one", b, rec, lambda x: "LR4521" in norm(text(x)), say)
    two = [r.image("two_a.png"), r.image("two_b.png"),
           {"type": "text", "text": "Each image contains text. Reply with the first image's text, then the second "
                                    "image's text, separated by a semicolon."}]
    b, rec = r.chat("img_two", dict(OFF, messages=[{"role": "user", "content": two}], temperature=0, max_tokens=32))
    r.check("img_two", b, rec, lambda x: "ALPHA17" in norm(text(x)) and "BRAVO42" in norm(text(x)), say)
    msgs = [{"role": "user", "content": one}]
    b, rec = r.chat("img_followup_turn1", dict(OFF, messages=msgs, temperature=0, max_tokens=32))
    if rec.get("error"):
        r.check("img_followup", b, rec, lambda x: False, say)
    else:
        msgs = msgs + [{"role": "assistant", "content": text(rec)},
                       {"role": "user", "content": "What is the number in that text plus 1? Reply with the number only."}]
        b, rec = r.chat("img_followup", dict(OFF, messages=msgs, temperature=0, max_tokens=16))
        r.check("img_followup", b, rec, lambda x: "4522" in text(x), say)
    small = [r.image("small.png"), {"type": "text", "text": "What colour is this image? Reply with one word."}]
    b, rec = r.chat("img_small", dict(OFF, messages=[{"role": "user", "content": small}], temperature=0, max_tokens=8))
    r.check("img_small", b, rec, lambda x: "RED" in norm(text(x)), say)
    large = [r.image("large.png"), {"type": "text", "text": "What text is in this image? Reply with the text only."}]
    b, rec = r.chat("img_large", dict(OFF, messages=[{"role": "user", "content": large}], temperature=0, max_tokens=32))
    r.check("img_large", b, rec, lambda x: "ZEBRA9031" in norm(text(x)), say)


def calls(rec):
    return [(c.get("name"), c.get("arguments")) for c in rec.get("tool_calls") or []]


def args_ok(rec):
    try:
        return all(isinstance(json.loads(a or ""), dict) for _, a in calls(rec))
    except ValueError:
        return False


def tools(r):
    base = dict(OFF, tools=TOOLS, temperature=0, max_tokens=256)
    ask = lambda q: [{"role": "user", "content": q}]  # noqa: E731
    show = lambda x: f"calls {calls(x)}; finish {x.get('finish_reason')}; " + say(x)  # noqa: E731
    b, rec = r.chat("tool_single", dict(base, messages=ask("What is the weather in Lisbon right now?")))
    r.check("tool_single", b, rec, lambda x: [n for n, _ in calls(x)] == ["get_weather"] and args_ok(x)
            and "lisbon" in (calls(x)[0][1] or "").lower(), show)
    b, rec = r.chat("tool_parallel", dict(base, parallel_tool_calls=True, messages=ask(
        "What is the weather and the local time in Tokyo right now? Call both tools in this turn.")))
    r.check("tool_parallel", b, rec, lambda x: {"get_weather", "get_time"} <= {n for n, _ in calls(x)} and args_ok(x),
            show)
    msgs = ask("What is the weather like in Paris right now?") + [
        {"role": "assistant", "content": None, "tool_calls": [{"id": "call_0", "type": "function", "function": {
            "name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]},
        {"role": "tool", "tool_call_id": "call_0", "content": "{\"temp_c\": 18, \"conditions\": \"light rain\"}"}]
    b, rec = r.chat("tool_multiturn", dict(base, messages=msgs))
    r.check("tool_multiturn", b, rec, lambda x: "18" in text(x) and not calls(x), show)
    b, rec = r.chat("tool_choice_required", dict(base, tool_choice="required", messages=ask("Hello there!")))
    r.check("tool_choice_required", b, rec, lambda x: bool(calls(x)) and args_ok(x), show)
    b, rec = r.chat("tool_choice_none", dict(base, tool_choice="none",
                                             messages=ask("What is the weather in Lisbon right now?")))
    r.check("tool_choice_none", b, rec, lambda x: not calls(x) and bool(text(x)), show)
    b, rec = r.chat("tool_choice_named", dict(base, tool_choice={"type": "function", "function": {"name": "get_time"}},
                                              messages=ask("What is the weather in Lisbon right now?")))
    r.check("tool_choice_named", b, rec, lambda x: [n for n, _ in calls(x)] == ["get_time"] and args_ok(x), show)

    def valid(x):
        try:
            o = json.loads(text(x))
        except ValueError:
            return False
        return (isinstance(o, dict) and set(o) == set(SCHEMA["properties"]) and isinstance(o["city"], str)
                and isinstance(o["country"], str) and isinstance(o["population_millions"], (int, float))
                and not isinstance(o["population_millions"], bool))
    b, rec = r.chat("json_schema", dict(OFF, temperature=0, max_tokens=128, messages=ask(
        "Give the most populous city of Japan, its country and its population in millions."),
        response_format={"type": "json_schema", "json_schema": {"name": "city", "strict": True, "schema": SCHEMA}}))
    r.check("json_schema", b, rec, valid, say)

    def obj(x):
        try:
            return isinstance(json.loads(text(x)), dict)
        except ValueError:
            return False
    b, rec = r.chat("json_object", dict(OFF, temperature=0, max_tokens=128, response_format={"type": "json_object"},
                                        messages=ask("Give a JSON object with keys name and age for a fictional person.")))
    r.check("json_object", b, rec, obj, say)


def thinking(r):
    q = [{"role": "user", "content": "A train leaves at 09:40 and arrives at 13:15 the same day. How long is the trip "
                                     "in minutes? Give the number only."}]
    leak = lambda x: "<think>" in text(x) or "</think>" in text(x)  # noqa: E731
    cases = [
        ("think_on", {"chat_template_kwargs": {"enable_thinking": True}}, True),
        ("think_default", {}, None),
        ("think_off_kwargs", OFF, False),
        ("effort_none", {"reasoning_effort": "none"}, False),
        ("effort_low", {"reasoning_effort": "low"}, True),
        ("effort_high", {"reasoning_effort": "high"}, True),
    ]
    for case, extra, want in cases:
        b, rec = r.chat(case, dict(extra, messages=q, temperature=0, max_tokens=2048))
        ok = (lambda x, want=want: bool(text(x)) and not leak(x) and
              (want is None or bool(x.get("reasoning_content")) == want))
        r.check(case, b, rec, ok, lambda x: say(x) + f"; reasoning_tokens {x.get('reasoning_tokens')}; "
                f"answer {'right' if '215' in text(x) else 'wrong'}")
    b, rec = r.chat("voice", {"chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "none",
                              "top_p": 0.8, "temperature": 0.7, "max_tokens": 200,
                              "messages": [{"role": "user", "content": "Hi! What's a good name for a grey cat?"}]})
    r.check("voice", b, rec, lambda x: bool(text(x)) and not x.get("reasoning_content") and not leak(x), say)


def streaming(r):
    ask = [{"role": "user", "content": "Name three primary colours of light, comma separated."}]
    b, rec = r.chat("stream_usage", dict(OFF, messages=ask, temperature=0, max_tokens=64))
    r.check("stream_usage", b, rec, lambda x: x.get("done") and x.get("completion_tokens") and x.get("prompt_tokens"),
            lambda x: f"[DONE] {x.get('done')}, {x.get('events')} events, usage prompt {x.get('prompt_tokens')} "
                      f"completion {x.get('completion_tokens')}")
    count = [{"role": "user", "content": "Count from 1 to 100 in digits, separated by commas and spaces. "
                                         "Output only the numbers."}]
    b, rec = r.chat("stream_stop", dict(OFF, messages=count, temperature=0, max_tokens=200, stop=["12"]))
    r.check("stream_stop", b, rec, lambda x: x.get("finish_reason") == "stop" and "12" not in text(x)
            and "11" in text(x), lambda x: f"finish {x.get('finish_reason')}; " + say(x))
    b, rec = r.chat("stream_length", dict(OFF, messages=count, temperature=0, max_tokens=16))
    r.check("stream_length", b, rec, lambda x: x.get("finish_reason") == "length" and x.get("completion_tokens") == 16,
            lambda x: f"finish {x.get('finish_reason')}, completion_tokens {x.get('completion_tokens')}")
    _, whole = r.chat("usage_whole", dict(OFF, messages=count, temperature=0, max_tokens=40), stream=False)
    b, rec = r.chat("usage_match", dict(OFF, messages=count, temperature=0, max_tokens=40))
    r.check("usage_match", b, rec, lambda x: text(x) == text(whole) and x.get("completion_tokens") ==
            whole.get("completion_tokens") == 40,
            lambda x: f"stream {x.get('completion_tokens')} tokens, whole {whole.get('completion_tokens')}; same text "
                      f"{text(x) == text(whole)}")


def sampling(r):
    base = dict(OFF, temperature=1.0, seed=7, max_tokens=48, messages=[{"role": "user", "content": STORY}])
    _, a = r.chat("sample_base", base, stream=False)
    ref = text(a)
    probes = [("seed_same", {}), ("seed_diff", {"seed": 8}), ("control_unknown_field", {"zz_unknown": 1}),
              ("temperature", {"temperature": 0.2}), ("top_p", {"top_p": 0.05}), ("top_k", {"top_k": 1}),
              ("min_p", {"min_p": 0.9}), ("repetition_penalty", {"repetition_penalty": 1.8}),
              ("presence_penalty", {"presence_penalty": 2.0}), ("frequency_penalty", {"frequency_penalty": 2.0}),
              ("dry", {"dry_multiplier": 2.0, "dry_allowed_length": 1})]
    for case, extra in probes:
        b, rec = r.chat(f"sample_{case}", dict(base, **extra), stream=False)
        if rec.get("error"):
            r.save(f"sample_{case}", b, rec, "refused" if r.refused(rec) else "broken", rec["error"][:200])
            continue
        same = text(rec) == ref
        if case in ("seed_same", "control_unknown_field"):
            state = "works" if same else "broken"
        elif case == "seed_diff":
            state = "works" if not same else "broken"
        else:
            state = "ignored" if same else "honoured"
        r.save(f"sample_{case}", b, rec, state, f"{'same as' if same else 'differs from'} base: {text(rec)[:90]!r}")


def context(r, ctx):
    r.save("context_configured", {}, {}, "works", f"--context {ctx}")
    msgs = [{"role": "user", "content": f"{document(int(ctx * 0.86), f'near-{time.time_ns()}')}\n\nIn one sentence, "
                                        "what is this document about?"}]
    b, rec = r.chat("context_near", dict(OFF, messages=msgs, temperature=0, max_tokens=48))
    r.check("context_near", b, rec, lambda x: bool(text(x)),
            lambda x: f"prompt_tokens {x.get('prompt_tokens')}; " + say(x))
    msgs = [{"role": "user", "content": f"{document(int(ctx * 1.3), f'over-{time.time_ns()}')}\n\nSummarize."}]
    t0 = time.monotonic()
    b, rec = r.chat("context_over", dict(OFF, messages=msgs, temperature=0, max_tokens=48))
    took = round(time.monotonic() - t0, 2)
    st = "works" if "context" in (rec.get("error") or "").lower() and not text(rec) else "broken"
    r.save("context_over", b, rec, st, f"streamed: HTTP {rec.get('status')} in {took} s, "
                                       f"{(rec.get('error') or text(rec))[:160]}")
    b, rec = r.chat("context_over_whole", dict(OFF, messages=msgs, temperature=0, max_tokens=48), stream=False)
    st = "works" if r.refused(rec) and "context" in (rec.get("error") or "").lower() else "broken"
    r.save("context_over_whole", b, rec, st, f"not streamed: HTTP {rec.get('status')}: "
                                             f"{(rec.get('error') or text(rec))[:160]}")


def cache(r):
    salt = str(time.time_ns())
    msgs = [{"role": "user", "content": f"{document(2500, salt)}\n\nSummarize the document in three bullets."}]
    _, t1 = r.chat("cache_turn1", dict(OFF, messages=msgs, temperature=0, max_tokens=128))
    msgs += [{"role": "assistant", "content": text(t1)},
             {"role": "user", "content": "Which section is the longest? Answer in one sentence."}]
    b, cached = r.chat("cache_turn2_cached", dict(OFF, messages=msgs, temperature=0, max_tokens=64))
    b2, fresh = r.chat("cache_turn2_uncached", dict(OFF, messages=msgs, temperature=0, max_tokens=64,
                                                    cache_salt=f"{salt}-fresh"))
    if fresh.get("error"):
        r.save("cache_turn2", b2, fresh, "missing" if r.refused(fresh) else "broken",
               f"cached TTFT {cached.get('ttft_s')} s ({cached.get('cached_tokens')} of {cached.get('prompt_tokens')}); "
               f"uncached comparison refused: {fresh['error'][:120]}")
        return
    note = ""
    if (fresh.get("cached_tokens") or 0) > 64:
        # cache_salt ignored (the engine reused the prefix anyway): measure cold vs cached on one identical request
        # instead, a new document the same size (the template strips leading whitespace, so only new text is cold);
        # the second send of the same request is then served from the cache.
        cold = [dict(msgs[0], content=msgs[0]["content"].replace(salt, f"{salt}-cold"))] + msgs[1:]
        b2, fresh = r.chat("cache_turn2_uncached_cold", dict(OFF, messages=cold, temperature=0, max_tokens=64))
        b, cached = r.chat("cache_turn2_cached_repeat", dict(OFF, messages=cold, temperature=0, max_tokens=64))
        note = "cache_salt ignored, so cold then repeat of one request; "
    ok = text(cached) == text(fresh) and (cached.get("cached_tokens") or 0) > 0 \
        and (fresh.get("cached_tokens") or 0) <= 64
    r.save("cache_turn2", b, {"cached": cached, "uncached": fresh}, "works" if ok else "broken",
           f"{note}cached TTFT {cached.get('ttft_s')} s ({cached.get('cached_tokens')} of {cached.get('prompt_tokens')} "
           f"cached) vs uncached {fresh.get('ttft_s')} s ({fresh.get('cached_tokens')} cached); same reply "
           f"{text(cached) == text(fresh)}")


def other(r):
    ask = [{"role": "user", "content": "What is the capital of France? One word."}]
    for case, extra, ok in (
            ("logprobs", {"logprobs": True, "top_logprobs": 2},
             lambda o: bool(((o.get("choices") or [{}])[0].get("logprobs") or {}).get("content"))),
            ("n_2", {"n": 2}, lambda o: len(o.get("choices") or []) == 2)):
        body = dict(OFF, **extra, model=r.tool, messages=ask, temperature=0.7, max_tokens=8)
        status, data = request(r.port, "POST", "/v1/chat/completions", body, 900)
        with open(os.path.join(r.out, f"{case}.json.raw"), "wb") as f:
            f.write(data)
        try:
            o = json.loads(data)
        except ValueError:
            o = {}
        st = ("works" if ok(o) else "broken") if status == 200 else ("missing" if 400 <= status < 500 else "broken")
        r.save(case, body, {"status": status, "body": o}, st, f"HTTP {status}: {data[:200].decode(errors='replace')}")
    # The drafter: TensorFold's own figures in a whole reply, and decode speed on code
    code = [{"role": "user", "content": f"[{time.time_ns()}] Write a Python function that parses an ISO 8601 date "
                                        "and returns the weekday name, with a docstring and three doctests."}]
    body = dict(OFF, model=r.tool, messages=code, temperature=0, max_tokens=256)
    status, data = request(r.port, "POST", "/v1/chat/completions", body, 900)
    o = json.loads(data) if status == 200 else {}
    tf, spec = o.get("tensorfold") or {}, o.get("speculative") or {}
    r.save("drafter", body, {"status": status, "tensorfold": tf, "speculative": spec},
           "works" if spec or tf.get("drafts") else "missing",
           f"drafts {tf.get('drafts')!r}; speculative {json.dumps(spec)[:120]}; {tf.get('tokens_per_second')} tok/s")
    # Speculative decoding's effect: client-side decode speed of a 512-token greedy code reply, streamed
    code = [{"role": "user", "content": f"[{time.time_ns()}] Write a complete, well commented Python module "
                                        "implementing a thread-safe LRU cache with a TTL per entry, a decorator that "
                                        "memoizes a function with it, and unittest tests."}]
    b, rec = r.chat("spec_decode_code", dict(OFF, messages=code, temperature=0, max_tokens=512))
    ttft, n, wall = rec.get("ttft_s"), rec.get("completion_tokens") or 0, rec.get("wall_s") or 0
    tps = round((n - 1) / (wall - ttft), 1) if ttft and n > 1 and wall > ttft else None
    rec["decode_tok_s"] = tps
    r.save("spec_decode_code", b, rec, "works" if tps and not rec.get("error") else "broken",
           f"decode {tps} tok/s over {n} tokens; TTFT {ttft} s")
    # Cancel recovery: a streamed reply dropped by the client after a few chunks, then the same short question twice;
    # the server must answer both, with the same greedy reply, and stay loaded
    long_ask = [{"role": "user", "content": f"[{time.time_ns()}] Write a 2000-word story about a lighthouse keeper."}]
    conn = http.client.HTTPConnection("127.0.0.1", r.port, timeout=120)
    conn.request("POST", "/v1/chat/completions", json.dumps(dict(OFF, model=r.tool, messages=long_ask, temperature=0,
                                                                   max_tokens=2000, stream=True)),
                 dict(ql.HEADERS, **{"Content-Type": "application/json"}))
    resp = conn.getresponse()
    got = 0
    while got < 20 and resp.readline():
        got += 1
    conn.close()  # drop the stream mid-reply
    after = []
    for i in range(2):
        b, rec = r.chat(f"cancel_after_{i}", dict(OFF, messages=ask, temperature=0, max_tokens=8))
        after.append(rec)
    st_ = json.loads(request(r.port, "GET", "/v1/tools")[1]).get("data", [{}])[0].get("state")
    ok = resp.status == 200 and all(not a.get("error") and "Paris" in text(a) for a in after) \
        and text(after[0]) == text(after[1]) and st_ in ql.LOADED
    r.save("cancel_recovery", {"dropped_after_lines": got, "then": ask}, {"after": after, "tool_state": st_},
           "works" if ok else "broken",
           f"dropped a stream after {got} lines; next replies {[text(a) for a in after]!r} "
           f"(TTFT {[a.get('ttft_s') for a in after]}); tool {st_}")
    body = {"model": r.tool, "input": "What is the capital of France? Answer in one word.", "max_output_tokens": 64,
            "reasoning": {"effort": "none"}}
    status, data = request(r.port, "POST", "/v1/responses", body, 900)
    with open(os.path.join(r.out, "responses.json.raw"), "wb") as f:
        f.write(data)
    st = "works" if status == 200 and b"Paris" in data else ("missing" if 400 <= status < 500 else "broken")
    r.save("responses", body, {"status": status}, st, f"HTTP {status}: {data[:200].decode(errors='replace')}")
    m = mcp_call(r.port, "chat", {"prompt": "Three facts about Canberra.", "reasoning": False, "max_tokens": 200}, 900)
    r.save("mcp_chat", {"prompt": "Three facts about Canberra.", "reasoning": False}, m,
           "works" if not m.get("is_error") and "Canberra" in (m.get("text") or "") else "broken",
           f"{m.get('wall_s')} s: {(m.get('text') or m.get('error') or '')[:140]!r}")


def run(args):
    cfg = ql.read_json(args.config)
    tool = next(t for t in cfg["tools"] if t["id"] == args.tool)
    out = os.path.join(os.path.abspath(args.out), args.tool)
    only = args.only.split(",") if args.only else None
    os.makedirs(out, exist_ok=bool(only))  # a full run starts clean; --only rewrites those sections' cases
    data = os.path.join(out, "data" if not only else f"data-{time.time_ns()}")
    t = dict(tool, keep_loaded=False, idle_ttl_s=3600)
    t.pop("residency", None)
    t.pop("qualification", None)
    dcfg = {"host": "127.0.0.1", "port": args.port, "data_dir": data, "reserve_bytes": 3 * GIB,
            "pairing": {"required": True}, "defaults": {"chat_completion": t["id"]}, "tools": [t]}
    os.makedirs(data)
    cpath = os.path.join(out, "daemon-config.json")
    ql.write_json(cpath, dcfg)
    tok = subprocess.run([args.bin, "pair", "token", "parity", "--scopes", "inference,read,manage", "--config", cpath,
                          "--data", data], capture_output=True, text=True)
    if tok.returncode:
        sys.exit(f"parity: pair token failed: {tok.stderr}")
    ql.HEADERS["Authorization"] = "Bearer " + tok.stdout.split()[0]
    ctx = int(t["options"]["server"][t["options"]["server"].index("--context") + 1])
    with open(os.path.join(out, "daemon.log"), "wb") as errf:
        p = subprocess.Popen([args.bin, "serve", "--config", cpath, "--host", "127.0.0.1", "--port", str(args.port),
                              "--data", data], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=errf)
    try:
        if not p.stdout.readline().startswith(b"localrouter listening on"):
            sys.exit("parity: the daemon did not start (daemon.log)")
        m = mcp_call(args.port, "load_model", {"model": t["id"]}, 900)
        deadline = time.monotonic() + 900
        while (st := json.loads(request(args.port, "GET", "/v1/tools")[1]).get("data", [{}])[0].get("state")) \
                not in ql.LOADED:
            if st in ("failed", "unloaded") or time.monotonic() > deadline:
                sys.exit(f"parity: {t['id']} is {st} after load_model: {m}")
            time.sleep(0.5)
        print(f"parity: {t['id']} loaded ({m.get('wall_s')} s)", flush=True)
        r = Run(args.port, t["id"], out, os.path.abspath(args.images))
        for section in (images, tools, thinking, streaming, sampling, cache, other):
            if not only or section.__name__ in only:
                section(r)
        if not only or "context" in only:
            context(r, ctx)
    finally:
        print(f"parity: daemon stopped {ql.stop_process(p, ql.STOP_GRACE_S)}", flush=True)
    return 0


ROWS = [("1. Images", ["img_one", "img_two", "img_followup", "img_small", "img_large"]),
        ("2. Tools", ["tool_single", "tool_parallel", "tool_multiturn", "tool_choice_required", "tool_choice_none",
                      "tool_choice_named", "json_schema", "json_object"]),
        ("3. Thinking", ["think_on", "think_default", "think_off_kwargs", "effort_none", "effort_low", "effort_high",
                         "voice"]),
        ("4. Streaming", ["stream_usage", "stream_stop", "stream_length", "usage_match"]),
        ("5. Sampling", ["sample_seed_same", "sample_seed_diff", "sample_control_unknown_field", "sample_temperature",
                         "sample_top_p", "sample_top_k", "sample_min_p", "sample_repetition_penalty",
                         "sample_presence_penalty", "sample_frequency_penalty", "sample_dry"]),
        ("6. Context", ["context_configured", "context_near", "context_over", "context_over_whole"]),
        ("7. Prompt cache", ["cache_turn2"]),
        ("8. Other", ["logprobs", "n_2", "drafter", "spec_decode_code", "cancel_recovery", "responses", "mcp_chat"])]


def matrix(args):
    out = os.path.abspath(args.out)
    lines = [f"| Row | Case | {' | '.join(args.tools)} |", "| --- | --- |" + " --- |" * len(args.tools)]
    for row, cases in ROWS:
        for case in cases:
            cells = []
            for tool in args.tools:
                path = os.path.join(out, tool, f"{case}.json")
                if not os.path.exists(path):
                    cells.append("not run")
                    continue
                d = ql.read_json(path)
                ex = d["excerpt"].replace("|", "\\|").replace("\n", " ")[:150]
                cells.append(f"**{d['state']}**: {ex} (`{tool}/{case}.json`)")
            lines.append(f"| {row} | {case} | {' | '.join(cells)} |")
    with open(os.path.join(out, "matrix.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    a = sub.add_parser("run")
    a.add_argument("--bin", required=True)
    a.add_argument("--config", required=True)
    a.add_argument("--tool", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--images", required=True)
    a.add_argument("--port", type=int, default=8191)
    a.add_argument("--only", help="comma-separated sections to re-run into an existing OUT/TOOL (images, tools, "
                                  "thinking, streaming, sampling, cache, other, context)")
    m = sub.add_parser("matrix")
    m.add_argument("--out", required=True)
    m.add_argument("--tools", nargs="+", required=True)
    args = ap.parse_args()
    return run(args) if args.mode == "run" else matrix(args)


if __name__ == "__main__":
    sys.exit(main())
