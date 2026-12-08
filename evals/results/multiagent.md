# Phase 6: single agent vs multi-agent

QA cells: judge score. Live incidents: the answer names the right cause and origin.

| system | local | multi_hop | global | QA all | live incidents: cause + origin | $ / task | LLM calls | p50 s |
|---|---|---|---|---|---|---|---|---|
| phase-4 agentic RAG (fixed plan/grade loop) | 0.98 | 0.90 | 0.81 | 0.92 | - | 0.0017 | 5.1 | 8.3 |
| single ReAct agent, all tools | 1.00 | 0.93 | 0.75 | 0.93 | 0.70 (n=20) | 0.0024 | 2.3 | 5.6 |
| supervisor + 3 specialists | 0.90 | 0.89 | 0.69 | 0.87 | 0.85 (n=20) | 0.0025 | 7.0 | 12.7 |

Run 1, before two prompt fixes (the router sent questions about PAST incidents to the root-cause analyst, which
has no documents; the writer summarized the researcher's answer and dropped steps):

| system | QA all | live incidents | $ / task | LLM calls | p50 s |
|---|---|---|---|---|---|
| single ReAct agent, all tools | 0.92 | 0.75 (n=20) | 0.0023 | 2.3 | 6.1 |
| supervisor + 3 specialists | 0.74 | 0.90 (n=20) | 0.0022 | 6.6 | 11.9 |

Run 2 (above): one multi-agent question hit the writer's token limit and is excluded (n=52).
