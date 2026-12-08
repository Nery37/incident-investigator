# Phase 5: reasoning methods for root cause

40 new incidents (alert, notes, logs with red herrings). Model: gpt-4.1-mini (the ensemble also uses gpt-4o-mini).

| method | root cause | origin service | both (95% CI) | $ / incident | LLM calls | p50 s |
|---|---|---|---|---|---|---|
| direct (zero-shot) | 0.95 | 0.88 | 0.85 (0.71-0.93) | 0.0007 | 1 | 0.8 |
| few-shot, 3 fixed examples | 0.93 | 0.88 | 0.82 (0.68-0.91) | 0.0009 | 1 | 0.9 |
| few-shot, 3 similar past incidents | 0.93 | 0.93 | 0.88 (0.74-0.95) | 0.0009 | 1 | 1.0 |
| Chain-of-Thought | 0.90 | 0.85 | 0.80 (0.65-0.90) | 0.0011 | 1 | 3.7 |
| self-consistency (5 CoT samples, vote) | 0.93 | 0.80 | 0.75 (0.60-0.86) | 0.0056 | 5 | 19.9 |
| ensemble (3 judges, vote) | 0.93 | 0.82 | 0.80 (0.65-0.90) | 0.0026 | 3 | 11.5 |

self-consistency (5 CoT samples, vote): all votes agree on 27/40 incidents (accuracy 0.96); split votes on 13 (accuracy 0.31).
ensemble (3 judges, vote): all votes agree on 24/40 incidents (accuracy 0.92); split votes on 16 (accuracy 0.62).
