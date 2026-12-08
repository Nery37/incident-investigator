# Phase 3: GraphRAG

## Extraction quality (precision / recall against the answer key)

| relation | gpt-4o-mini (raw) P / R | gpt-4o-mini + catalog provenance P / R | gpt-4.1-mini (raw) P / R | gpt-4.1-mini + catalog provenance P / R |
|---|---|---|---|---|
| DEPENDS_ON | 0.53 / 1.00 | 1.00 / 1.00 | 0.61 / 1.00 | 1.00 / 1.00 |
| OWNED_BY | 0.98 / 1.00 | 1.00 / 1.00 | 0.96 / 1.00 | 1.00 / 1.00 |
| ORIGINATED_IN | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| DEGRADED | 1.00 / 0.95 | 1.00 / 0.95 | 1.00 / 1.00 | 1.00 / 1.00 |
| CAUSED_BY | 0.95 / 0.95 | 0.95 / 0.95 | 1.00 / 1.00 | 1.00 / 1.00 |
| COVERS_SERVICE | 0.97 / 0.93 | 0.97 / 0.93 | 0.87 / 0.85 | 0.87 / 0.85 |
| COVERS_CAUSE | 1.00 / 0.78 | 1.00 / 0.78 | 1.00 / 0.85 | 1.00 / 0.85 |
| DECIDES_ON | 1.00 / 0.81 | 1.00 / 0.81 | 0.40 / 0.56 | 0.40 / 0.56 |
| ALL | 0.86 / 0.94 | 0.99 / 0.94 | 0.84 / 0.94 | 0.93 / 0.94 |
| reversed DEPENDS_ON edges | 32 | 0 | 3 | 0 |
| attribute: severity | 1.00 | 1.00 | 1.00 | 1.00 |
| attribute: date | 1.00 | 1.00 | 1.00 | 1.00 |
| attribute: tier | 1.00 | 1.00 | 1.00 | 1.00 |

## Answers by question type

Cells: judge score (1 correct, 0.5 partial, 0 wrong) / item recall (share of the reference's ids, names and numbers present in the answer; prose-only references have no items).

| mode | local (n=25) | multi_hop (n=20) | global (n=8) | all | p50 s |
|---|---|---|---|---|---|
| vector | 0.86 / 0.87 | 0.53 / 0.61 | 0.25 / 0.14 | 0.64 / 0.65 | 3.0 |
| local | 0.32 / 0.59 | 0.95 / 0.90 | 0.00 / 0.00 | 0.50 / 0.61 | 1.9 |
| local_text | 0.90 / 0.82 | 0.90 / 0.92 | 0.19 / 0.14 | 0.79 / 0.76 | 2.8 |
| global | 0.16 / 0.53 | 0.25 / 0.33 | 0.19 / 0.18 | 0.20 / 0.40 | 5.6 |
| table | 0.24 / 0.58 | 0.42 / 0.51 | 0.62 / 0.64 | 0.37 / 0.56 | 1.5 |
