# De-flutter window 0.12s -> 0.06s — 2026-12-20 (session 9b)

Segmentation sweep on fresh vocal-line queries (seed 20261220,
n=150, f0 tracks cached; other knobs — median_k, min_note_s,
max_gap_s — were flat). The 0.12s de-flutter absorption was eating
real stepwise melody notes: extracted/performed note count 0.70.
At 0.06s the count is 1.05 (0.03s: 1.13, worse match; 0.09s: 0.81).

Candidate-restricted (pool 400 + true): ALL top-1/top-5
48.7/58.7% (0.12s) -> 58.7/67.3% (0.06s); good 76.7 -> 91.7,
bad 25.0 -> 35.0, offkey 40.0 -> 40.0 top-1.

End-to-end (12,687-song catalog, same fresh 150, fractional
matcher): ALL 47.3/55.3% -> 55.3/58.7%; good 76.7/86.7 ->
91.7/96.7; bad 23.3/30.0 -> 26.7/28.3; offkey 36.7/43.3 ->
40.0/43.3. Latency 0.92 -> 1.29s/query (more notes survive to
the DP). Synthesized proxy only — human gate still open.

Seed-DB proxy (n=50): 78/80% -> 82/86%.

Same lesson as min_note_s (2026-12-18): short segments are
usually real notes, not artifacts.
