# Gate recording checklist — 50 hums

Phone voice recorder, quiet room, phone ~30cm away. Hum/sing/whistle the main hook 10–15s per song. Save each file with the
exact name below (m4a as-is, no conversion). Don't re-record for polish — flubs are data, especially on bad/offkey slots.
Don't know a song? Swap in any song you know from the same segment and edit that row of ground_truth.csv to match.

| # | file | song | segment | quality aim | slot |
|---|------|------|---------|-------------|------|
| 1 | 01-hey-jude.m4a | Hey Jude — The Beatles | pop | good | in_db |
| 2 | 02-yesterday.m4a | Yesterday — The Beatles | pop | good | in_db |
| 3 | 03-let-it-be.m4a | Let It Be — The Beatles | pop | bad | in_db |
| 4 | 04-imagine.m4a | Imagine — John Lennon | pop | good | in_db |
| 5 | 05-bohemian-rhapsody.m4a | Bohemian Rhapsody — Queen | pop | offkey | in_db |
| 6 | 06-dancing-queen.m4a | Dancing Queen — ABBA | pop | good | in_db |
| 7 | 07-billie-jean.m4a | Billie Jean — Michael Jackson | pop | good | in_db |
| 8 | 08-hotel-california.m4a | Hotel California — Eagles | pop | bad | in_db |
| 9 | 09-wonderwall.m4a | Wonderwall — Oasis | pop | good | in_db |
| 10 | 10-my-heart-will-go-on.m4a | My Heart Will Go On — Celine Dion | pop | offkey | in_db |
| 11 | 11-smells-like-teen-spirit.m4a | Smells Like Teen Spirit — Nirvana | pop | good | in_db |
| 12 | 12-every-breath-you-take.m4a | Every Breath You Take — The Police | pop | good | in_db |
| 13 | 13-take-on-me.m4a | Take On Me — a-ha | pop | bad | in_db |
| 14 | 14-africa.m4a | Africa — Toto | pop | good | in_db |
| 15 | 15-perfect.m4a | Perfect — Ed Sheeran | pop | offkey | coverage_probe |
| 16 | 16-shape-of-you.m4a | Shape of You — Ed Sheeran | pop | good | coverage_probe |
| 17 | 17-someone-like-you.m4a | Someone Like You — Adele | pop | good | coverage_probe |
| 18 | 18-counting-stars.m4a | Counting Stars — OneRepublic | pop | bad | coverage_probe |
| 19 | 19-viva-la-vida.m4a | Viva La Vida — Coldplay | pop | good | coverage_probe |
| 20 | 20-let-her-go.m4a | Let Her Go — Passenger | pop | offkey | coverage_probe |
| 21 | 21-tum-hi-ho.m4a | Tum Hi Ho | bollywood | good | placeholder |
| 22 | 22-kal-ho-naa-ho.m4a | Kal Ho Naa Ho | bollywood | good | placeholder |
| 23 | 23-kuch-kuch-hota-hai.m4a | Kuch Kuch Hota Hai | bollywood | bad | placeholder |
| 24 | 24-chaiyya-chaiyya.m4a | Chaiyya Chaiyya | bollywood | good | placeholder |
| 25 | 25-pehla-nasha.m4a | Pehla Nasha | bollywood | offkey | placeholder |
| 26 | 26-tujhe-dekha-to.m4a | Tujhe Dekha To | bollywood | good | placeholder |
| 27 | 27-jai-ho.m4a | Jai Ho | bollywood | good | placeholder |
| 28 | 28-dil-diyan-gallan.m4a | Dil Diyan Gallan | bollywood | bad | placeholder |
| 29 | 29-ae-dil-hai-mushkil.m4a | Ae Dil Hai Mushkil | bollywood | good | placeholder |
| 30 | 30-gerua.m4a | Gerua | bollywood | offkey | placeholder |
| 31 | 31-jana-gana-mana.m4a | Jana Gana Mana | bollywood | good | placeholder |
| 32 | 32-hum-honge-kamyab.m4a | Hum Honge Kamyab | bollywood | good | placeholder |
| 33 | 33-kesariya.m4a | Kesariya — Arijit Singh | bollywood | bad | coverage_probe |
| 34 | 34-channa-mereya.m4a | Channa Mereya — Arijit Singh | bollywood | good | coverage_probe |
| 35 | 35-apna-bana-le.m4a | Apna Bana Le — Arijit Singh | bollywood | offkey | coverage_probe |
| 36 | 36-desire.m4a | Desire — U2 | obscure | good | in_db |
| 37 | 37-downer.m4a | Downer — Nirvana | obscure | good | in_db |
| 38 | 38-blessed.m4a | Blessed — John Elton | obscure | bad | in_db |
| 39 | 39-i-can-t-quit-you-baby.m4a | I Can't Quit You Baby — Led Zeppelin | obscure | good | in_db |
| 40 | 40-real-sugar.m4a | Real Sugar — Roxette | obscure | offkey | in_db |
| 41 | 41-princes-of-the-universe.m4a | Princes of the Universe — Queen | obscure | good | in_db |
| 42 | 42-i-can-t-dance.m4a | I Can't Dance — Genesis | obscure | good | in_db |
| 43 | 43-all-in-a-mouse-s-night.m4a | All in a Mouse's Night — Genesis | obscure | bad | in_db |
| 44 | 44-stiletto.m4a | Stiletto — Billy Joel | obscure | good | in_db |
| 45 | 45-beatle-medley.m4a | Beatle (medley) — The Beatles | obscure | offkey | in_db |
| 46 | 46-keep-yourself-alive.m4a | Keep Yourself Alive — Queen | obscure | good | in_db |
| 47 | 47-before-you-accuse-me.m4a | Before You Accuse Me — Eric Clapton | obscure | good | in_db |
| 48 | 48-falling-into-you.m4a | Falling Into You — Celine Dion | obscure | bad | in_db |
| 49 | 49-blue-suede-shoes.m4a | Blue Suede Shoes — Elvis Presley | obscure | good | in_db |
| 50 | 50-bedtime-story.m4a | Bedtime Story — Madonna | obscure | offkey | in_db |

Slot meanings: in_db = in our catalog (matcher head-to-head);
placeholder = Bollywood seed encoding from memory (catalog-gap
measure); coverage_probe = modern hit not in our catalog
(coverage measure). See gate_kit.py docstring.

When done: `python3 benchmark_human.py <hum_dir> <hum_dir>/ground_truth.csv --preflight` first, then the real
run with ACRCLOUD_* env vars from the trial signup.
