# KnowLine-4B corpus comparison (MLX bf16 reference vs rebuilt SubFrame bf16)

```
54 questions: same top answer 54/54; max |dp| per question: median 0.0002, p90 0.0053, max 0.0310; KL(ref||other) mean 0.00012 max 0.00193
expected answers right: ref 52/53, other 52/53
largest deltas (case question: ref top p -> other top p, expected):
  0.0310  noul-6 q: true 0.562 -> true 0.531  (true)
  0.0159  multi-0 urgency: 0 0.549 -> 0 0.559  (0)
  0.0136  computer-3 next: ask_user 0.730 -> ask_user 0.717  (ask_user)
  0.0100  voice-ctx-0 route: generate_image 0.917 -> generate_image 0.907  (generate_image)
  0.0097  score-0 q: 3 0.907 -> 3 0.917  (3)
  0.0083  score-sentiment q: 0 0.921 -> 0 0.930  (0)
  0.0053  long-once alarm: false 0.953 -> false 0.958  (false)
  0.0048  noul-2 q: true 0.958 -> true 0.963  (true)
```
