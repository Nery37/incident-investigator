# Phase 6: long-term memory (LangGraph Store)

40 new incidents in date order. The Store starts with the 60 confirmed 2025 investigations; after each new
incident the confirmed answer is written to it. Accuracy = right cause AND right origin, 95% Wilson intervals.
Model: gpt-4.1-mini, Chain-of-Thought with and without recalled past cases in the prompt.

## Run 1: recall by alert + notes, top 3

| incidents | n | CoT | CoT + long-term memory |
|---|---|---|---|
| repeated (same cause and origin seen before) | 17 | 0.76 (0.53-0.90) | 0.76 (0.53-0.90) |
| new | 23 | 0.83 (0.63-0.93) | 0.91 (0.73-0.98) |
| all | 40 | 0.80 (0.65-0.90) | 0.85 (0.71-0.93) |

Memory fixed 3 incidents and broke 1. But the matching past case was recalled for only 5 of the 17 repeated
incidents: alert and notes describe the downstream symptoms (the red herrings), while the stored summaries are
written from the origin's point of view.

## Run 2: recall by alert + notes + logs, top 5

Offline check first (no LLM): adding the logs, which carry the origin's hint, found the matching past case for
11 of 13 repeated incidents at k=5, against 7 of 13 before.

| incidents | n | CoT | CoT + long-term memory |
|---|---|---|---|
| repeated (same cause and origin seen before) | 17 | 0.82 (0.59-0.94) | 0.76 (0.53-0.90) |
| new | 23 | 0.83 (0.63-0.93) | 0.74 (0.54-0.87) |
| all | 40 | 0.82 (0.68-0.91) | 0.75 (0.60-0.86) |

Memory fixed 2 incidents and broke 5: with five past cases in the prompt, the model anchored on similar-looking
but different incidents.

## Conclusion

Neither run shows a difference beyond noise (CoT alone moved 0.02 between identical runs; all intervals
overlap). Better recall did not turn into better answers: more past cases in the prompt anchored the model.
Decision: the multi-agent system keeps the Store, but shows the similar confirmed incidents to the human next to
the hypothesis instead of injecting them into the reasoning prompt.
