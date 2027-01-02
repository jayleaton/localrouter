# Inkling-2-Mini probe receipts

## Interleaved multi-chat probe (two long sessions plus a short request)

- long0: ttft=74.9105 s, wall=78.8965 s, decode_tps=15.81, completion=64, finish=length
- long1: ttft=74.9108 s, wall=79.0988 s, decode_tps=15.04, completion=64, finish=length
- short: ttft=1.6779 s, wall=4.409 s, decode_tps=23.07, completion=64, finish=length
- total_wall=79.1 s

## Tool-call probe

- tool_probe_s=3.73 s; finish_reason=tool_calls; tool `configure_service` with `dry_run=true`, `limits.mode=strict`, `limits.retries=3`, `port=8443`, `service=worker-api`, `tags=[blue, canary]`; usage prompt=297, completion=198, total=495; token_sha=`5c72ecebfac6`.
- decode_probe_s=0.82 s; usage prompt=23, completion=32, total=55; token_sha=`e1aa2d9cc7e5`.
