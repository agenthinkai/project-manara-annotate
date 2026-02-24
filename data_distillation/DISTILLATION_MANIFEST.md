# Data Distillation Manifest — Manara-Annotate v1.0

## Teacher Model

| Parameter | Value |
|---|---|
| **Teacher Model** | `gpt-4.1-mini` (OpenAI) |
| **Role** | Synthetic instruction-label pair generation |
| **Total Pairs Generated** | 50,000 |
| **Generation Date** | February 2026 |
| **Sovereign Note** | Teacher model used only for offline data generation. No teacher model dependency at inference time. |

## Seed Datasets

| Dataset | Task | Samples | License | Source |
|---|---|---|---|---|
| ArSarcasm-v1 | Sarcasm + Sentiment | 10,547 | CC BY 4.0 | HuggingFace |
| QADI | Dialect Identification | 540,590 | CC BY 4.0 | QCRI/arbml |
| ASTD | Arabic Sentiment | 9,694 | Research | arbml |

## Synthetic Data Distribution

| Task | Samples | Kuwaiti Focus |
|---|---|---|
| Dialect Detection | 12,500 | Kuwaiti markers: شلونك، وايد، چذي، يبه، هالحين |
| Sarcasm Detection | 15,000 | Khaleeji sarcasm vs. literal intent |
| Regional NER | 10,000 | NBK, KOC, CBK, KNPC, KPC, PACI |
| PII Redaction | 12,500 | Civil IDs, phone numbers, addresses (DPPR-aligned) |

## Quality Controls

- Confidence threshold: ≥ 0.85 for all teacher-generated labels
- Dialect verification: Native Kuwaiti lexicon cross-check
- PII audit: DPPR-compliant redaction before training ingestion
- Bias mitigation: Balanced dialect distribution (no MSA dominance)
