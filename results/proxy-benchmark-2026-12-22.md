# Proxy benchmark — synthesized hums (NOT the human gate)

- n=50 proxy hums, seed DB=43 songs, seed=20261212
- **Top-1: 80% · Top-5: 94%**
- Runtime: 0.09s/hum end-to-end (CPU, this VM)

| segment | n | top-1 | top-5 |
|---|---|---|---|
| bollywood | 15 | 80% | 93% |
| classical | 8 | 88% | 88% |
| folk | 8 | 75% | 100% |
| pop | 19 | 79% | 95% |

| variant | n | top-1 | top-5 |
|---|---|---|---|
| bad | 20 | 60% | 90% |
| good | 20 | 100% | 100% |
| offkey | 10 | 80% | 90% |

## Top-1 misses (10)

- shave-haircut [pop/offkey] -> beethoven-5 (top5_hit=True, extracted 6 notes from 7-note excerpt)
- dil-diyan-gallan [bollywood/bad] -> hum-honge-kamyab (top5_hit=True, extracted 25 notes from 14-note excerpt)
- yankee-doodle [folk/bad] -> oh-susanna (top5_hit=True, extracted 10 notes from 15-note excerpt)
- twinkle [pop/bad] -> kuch-kuch-hota-hai (top5_hit=True, extracted 16 notes from 11-note excerpt)
- canon-in-d [classical/offkey] -> auld-lang-syne (top5_hit=False, extracted 16 notes from 8-note excerpt)
- greensleeves [folk/bad] -> oh-susanna (top5_hit=True, extracted 13 notes from 12-note excerpt)
- dil-diyan-gallan [bollywood/bad] -> yankee-doodle (top5_hit=True, extracted 25 notes from 14-note excerpt)
- frere-jacques [pop/bad] -> tujhe-dekha-to (top5_hit=True, extracted 17 notes from 10-note excerpt)
- jai-ho [bollywood/bad] -> london-bridge (top5_hit=False, extracted 9 notes from 14-note excerpt)
- mary-lamb [pop/bad] -> frere-jacques (top5_hit=False, extracted 12 notes from 10-note excerpt)

Reminder: synthesized proxy only. The kill-rule gate is 50 human
hums vs ACRCloud (see ../benchmark-plan-2026-12-11.md).
