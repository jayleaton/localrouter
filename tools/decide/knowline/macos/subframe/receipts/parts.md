# KnowLine-4B per-kernel timings

```
gdn_chain rows=2048          1.362 ms
gdn_chain rows=576           0.382 ms
conv_silu rows=2048          0.087 ms
gdn_split_norm rows=2048     0.029 ms
gdn_norm_gate rows=2048      0.056 ms
attn_softmax 1024x2048       0.014 ms
gather_q_sub 1024            0.005 ms
attn_gate_out 1024           0.005 ms
QK^T 1024x2048x256           0.018 ms
PV 1024x256x2048             0.038 ms
rmsnorm_add rows=2048        0.034 ms
silu_mul rows=2048           0.102 ms
gemm gate 2048x9216x2560     0.958 ms
gemm down 2048x2560x9216     1.145 ms
lm_head 64x248320x2560       1.657 ms
```
