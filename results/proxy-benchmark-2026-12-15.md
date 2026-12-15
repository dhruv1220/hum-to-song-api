# Proxy benchmark — synthesized hums (NOT the human gate)

- n=50 proxy hums, seed DB=43 songs, seed=20261212
- **Top-1: 76% · Top-5: 78%**
- Runtime: 0.09s/hum end-to-end (CPU, this VM)

| segment | n | top-1 | top-5 |
|---|---|---|---|
| bollywood | 15 | 67% | 73% |
| classical | 8 | 88% | 88% |
| folk | 8 | 62% | 62% |
| pop | 19 | 84% | 84% |

| variant | n | top-1 | top-5 |
|---|---|---|---|
| bad | 20 | 55% | 60% |
| good | 20 | 100% | 100% |
| offkey | 10 | 70% | 70% |

## Top-1 misses (12)

- kal-ho-naa-ho [bollywood/offkey] -> tum-hi-ho (top5_hit=False, extracted 8 notes from 14-note excerpt)
- oh-susanna [folk/bad] -> gerua (top5_hit=False, extracted 10 notes from 13-note excerpt)
- gerua [bollywood/bad] -> scarborough-fair (top5_hit=False, extracted 8 notes from 13-note excerpt)
- shave-haircut [pop/offkey] -> london-bridge (top5_hit=False, extracted 6 notes from 7-note excerpt)
- dil-diyan-gallan [bollywood/bad] -> when-the-saints (top5_hit=False, extracted 11 notes from 14-note excerpt)
- yankee-doodle [folk/bad] -> oh-susanna (top5_hit=False, extracted 10 notes from 15-note excerpt)
- twinkle [pop/bad] -> kal-ho-naa-ho (top5_hit=False, extracted 6 notes from 11-note excerpt)
- canon-in-d [classical/offkey] -> auld-lang-syne (top5_hit=False, extracted 6 notes from 8-note excerpt)
- greensleeves [folk/bad] -> oh-susanna (top5_hit=False, extracted 9 notes from 12-note excerpt)
- dil-diyan-gallan [bollywood/bad] -> mary-lamb (top5_hit=True, extracted 14 notes from 14-note excerpt)
- frere-jacques [pop/bad] -> jingle-bells (top5_hit=False, extracted 7 notes from 10-note excerpt)
- jai-ho [bollywood/bad] -> london-bridge (top5_hit=False, extracted 9 notes from 14-note excerpt)

Reminder: synthesized proxy only. The kill-rule gate is 50 human
hums vs ACRCloud (see ../benchmark-plan-2026-12-11.md).
