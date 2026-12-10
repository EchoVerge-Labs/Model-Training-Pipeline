# Data Selection Report

Target: 1.0h | Realised: 1.0h
Holdout: 0.2h
Longest training clip: 228.6s

## Catalog cleaning

- to_train=yes rows: 33,307
- exact repeats removed: 996
- unresolvable, set aside (see unresolved_clips.csv): 1148 (ambiguous 1148, no_match 0, duplicate_path 0)
- candidates for selection: 31,163
- contamination blocklist: MISSING (data/catalog/eval_contamination_blocklist.txt)

## By Language

- sinhala: 0.5h
- tamil: 0.5h

## By Genre (top 10)

- drama: 0.3h
- podcast_or_discussion: 0.2h
- news: 0.2h
- political_speech: 0.2h
- vlog: 0.1h

## Top 10 sources by hours

Check for a single source dominating the training set.

| Rank | source_id | Hours | % of train | Segments | Title |
|---|---|---|---|---|---|
| 1 | 9fd3603eb2c7c57a | 0.25 | 24.3% | 26 | බුදු පිළිම විකුනලා සෙනඟ හොයන නාමල්- Politicore Podcast 152 |
| 2 | ed40195e1e071cb1 | 0.14 | 13.6% | 50 | Maayavi (මායාවී) \| Episode 468 \| 30th June 2026 \| Sirasa TV |
| 3 | bbed04faf3ac1f97 | 0.13 | 12.9% | 5 | Suyadheena Seidhi Paarvai – (08-04-2024) |
| 4 | 1333111b0f3676ce | 0.09 | 9.2% | 16 | Andun Kundun (අන්දුන් කුන්දුන්) කොදු වෙදා \| 07th June 2026 \| Sirasa TV |
| 5 | 21cdd75ceeb8e363 | 0.07 | 6.4% | 2 | Dr.அர்ச்சுனாவால் முன்வைக்கப்பட்ட குற்றச்சாட்டை கையிலெடுத்த வைத்தியர் \| Samugamnews |
| 6 | e3b6a32cc7edbfe9 | 0.03 | 2.5% | 5 | LIVE @ 11.25 - 07/09/2023 |
| 7 | 9956cd1b0d96e5f2 | 0.02 | 2.3% | 5 | LIVE @ 3.25 - 24/08/2023 |
| 8 | ec94134b-ec44-40e1-9f6d-7d1c385b8807 | 0.02 | 2.3% | 3 | Thillu Mullu - Vasantham TV (12-06-2016) "Thannikulla Neruppu " |
| 9 | e183de25-4026-4fae-a158-660710f75e87 | 0.02 | 2.3% | 3 | Thillu Mullu (18-11-2018) |
| 10 | a6bd8769d09ffd31 | 0.02 | 2.0% | 1 | #shortsviral #comedy #trendingshorts #entertainment #couplecomedy |

## Channels: 36 train, 3 holdout, 0 overlap
