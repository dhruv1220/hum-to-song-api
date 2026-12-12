# Proxy benchmark — synthesized hums (NOT the human gate)

- n=50 proxy hums, seed DB=43 songs, seed=20261212
- **Top-1: 70% · Top-5: 86%**
- Runtime: 0.36s/hum end-to-end (CPU, this VM)

| segment | n | top-1 | top-5 |
|---|---|---|---|
| bollywood | 15 | 67% | 80% |
| classical | 8 | 88% | 100% |
| folk | 8 | 50% | 75% |
| pop | 19 | 74% | 90% |

| variant | n | top-1 | top-5 |
|---|---|---|---|
| bad | 20 | 50% | 70% |
| good | 20 | 100% | 100% |
| offkey | 10 | 50% | 90% |

## Top-1 misses (15)

- kal-ho-naa-ho [bollywood/offkey] -> tum-hi-ho (top5_hit=True, extracted 8 notes from 14-note excerpt)
- oh-susanna [folk/bad] -> gerua (top5_hit=False, extracted 10 notes from 13-note excerpt)
- gerua [bollywood/bad] -> scarborough-fair (top5_hit=False, extracted 8 notes from 13-note excerpt)
- shave-haircut [pop/offkey] -> london-bridge (top5_hit=False, extracted 6 notes from 7-note excerpt)
- deck-the-halls [pop/offkey] -> jana-gana-mana (top5_hit=True, extracted 9 notes from 12-note excerpt)
- dil-diyan-gallan [bollywood/bad] -> when-the-saints (top5_hit=False, extracted 11 notes from 14-note excerpt)
- yankee-doodle [folk/bad] -> oh-susanna (top5_hit=True, extracted 10 notes from 15-note excerpt)
- twinkle [pop/bad] -> kal-ho-naa-ho (top5_hit=True, extracted 6 notes from 11-note excerpt)
- canon-in-d [classical/offkey] -> amazing-grace (top5_hit=True, extracted 6 notes from 8-note excerpt)
- greensleeves [folk/bad] -> oh-susanna (top5_hit=False, extracted 9 notes from 12-note excerpt)
- scarborough-fair [folk/offkey] -> kuch-kuch-hota-hai (top5_hit=True, extracted 11 notes from 15-note excerpt)
- frere-jacques [pop/bad] -> jingle-bells (top5_hit=False, extracted 7 notes from 10-note excerpt)
- ae-dil-hai-mushkil [bollywood/bad] -> mary-lamb (top5_hit=True, extracted 13 notes from 14-note excerpt)
- jai-ho [bollywood/bad] -> london-bridge (top5_hit=False, extracted 9 notes from 14-note excerpt)
- mary-lamb [pop/bad] -> happy-birthday (top5_hit=True, extracted 7 notes from 10-note excerpt)

Reminder: synthesized proxy only. The kill-rule gate is 50 human
hums vs ACRCloud (see ../benchmark-plan-2026-12-11.md).
