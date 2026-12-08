# Phase 3b: document processing

Field-level grades of IncidentRecord extraction (gpt-4o-mini). 'wrong' = a confident wrong value; 'null' = the model said the document does not state it.

| source | schema | n | correct | wrong (fabricated) | null (to review) | parse s/doc | date | start_time | duration_min | severity | origin_service | root_cause | affected_services | detected_by |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| markdown | required | 20 | 1.00 | 0.00 | 0.00 | 0.0 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| markdown | nullable | 20 | 1.00 | 0.00 | 0.00 | 0.0 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| markdown | nullable + verified quotes | 20 | 0.95 | 0.00 | 0.05 | 0.0 | 0.95 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.65 |
| pdf text layer | required | 20 | 1.00 | 0.00 | 0.00 | 0.4 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| pdf text layer | nullable | 20 | 0.99 | 0.01 | 0.00 | 0.4 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.90 |
| pdf text layer | nullable + verified quotes | 20 | 0.94 | 0.01 | 0.06 | 0.4 | 0.95 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.55 |
| scan (OCR) | required | 8 | 0.88 | 0.12 | 0.00 | 11.2 | 0.62 | 1.00 | 0.75 | 0.88 | 1.00 | 0.88 | 1.00 | 0.88 |
| scan (OCR) | nullable | 8 | 0.88 | 0.11 | 0.02 | 11.2 | 0.62 | 1.00 | 0.88 | 0.88 | 1.00 | 0.88 | 1.00 | 0.75 |
| scan (OCR) | nullable + verified quotes | 8 | 0.77 | 0.02 | 0.22 | 11.2 | 0.50 | 1.00 | 0.62 | 0.62 | 1.00 | 0.75 | 1.00 | 0.62 |

0 of 144 extractions needed the repair retry; 0 went to the human queue.
