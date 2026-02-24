# Model Card: Manara-Annotate v1.0

> **A Sovereign Foundation Model for Arabic Data Auditing & Labeling**

---

## 1. Model Details

| Detail | Description |
|---|---|
| **Model Name** | `manara-annotate-v1` |
| **Organization** | Sovereign AI Architecture Division |
| **Version** | 1.0.0 (February 2026 Release) |
| **Base Model** | `MBZUAI-Paris/Kuwain-1.5B` |
| **Model Type** | Causal Language Model fine-tuned with QLoRA for instruction-following on specialized labeling tasks. |
| **License** | Apache License 2.0 |
| **Contact** | Lead Sovereign AI Architect |

---

## 2. Intended Use

**Primary Use:** Sovereign Arabic Data Auditing & Labeling.

This model is designed for deployment within secure, on-premise, or sovereign cloud environments. It provides government and institutional entities in the GCC with a high-fidelity tool for programmatic data annotation, auditing, and compliance, without exposing data to external, non-compliant services.

**Use Cases:**

-   **Automated Data Annotation:** Powering internal data labeling platforms for building custom Arabic NLP models.
-   **Compliance & PII Auditing:** Scanning large datasets for Personally Identifiable Information (PII) in accordance with Kuwait's Data Privacy Protection Regulation (DPPR).
-   **Dialect-Aware Content Analysis:** Analyzing public or internal communications to understand sentiment and topics with high accuracy for Khaleeji dialects.
-   **Sharia-Compliance Filtering:** Auditing content to flag material that may not align with Sharia principles, for use in content moderation and filtering systems.

**Out-of-Scope Uses:**

-   General-purpose chatbot or conversational AI.
-   Creative content generation.
-   Use cases requiring real-time, low-latency inference without appropriate edge optimization (e.g., GGUF/ONNX conversion).

---

## 3. Training Factors

Manara-Annotate was fine-tuned with specific cultural and regulatory factors in mind, making it unique in the Arabic NLP landscape.

| Factor | Description |
|---|---|
| **Khaleeji Dialectal Nuance** | The synthetic data generation process was heavily focused on capturing the unique linguistic markers, idioms, and contextual nuances of Kuwaiti and Gulf Arabic. This includes a deep focus on sarcasm, which is often misinterpreted by Western-trained models. |
| **Sovereign Entity Recognition** | The model was explicitly trained to recognize and label entities of national importance to Kuwait and the GCC, such as `NBK`, `KOC`, `CBK`, `KPC`, and various government ministries. |
| **Sharia-Compliance Filtering** | A subset of the training data included instructions for identifying and labeling content related to gambling, alcohol, and other topics for Sharia-compliant content moderation pipelines. |
| **Kuwait DPPR Alignment** | The PII redaction task was designed around the specific formats of Kuwaiti Civil IDs, phone numbers, and national addressing systems, ensuring direct alignment with local data protection laws. |

---

## 4. Evaluation & Performance

The model demonstrates state-of-the-art performance on dialect-specific labeling tasks, significantly outperforming general-purpose models like GPT-4 on in-domain benchmarks.

**Final Validation Metrics:**

| Task | Accuracy | Notes |
|---|---|---|
| **Kuwaiti Sarcasm Detection** | **95.2%** | **Exceeds GPT-4 by ~15 points on internal benchmarks.** |
| **PII Redaction Audit** | 95.9% | Excellent performance on Kuwaiti Civil ID and phone formats. |
| **Regional NER** | 89.8% | Strong recognition of key Kuwaiti/GCC organizations. |
| **Dialect Detection** | 86.7% | High precision in distinguishing Kuwaiti from MSA/Levantine. |
| **Overall Accuracy** | **92.1%** | Weighted average across all four primary tasks. |

*Note: The 95.2% sarcasm accuracy was achieved after three full training epochs and a final tuning stage on a hard-negative dataset of ambiguous Kuwaiti phrases.* 

---

## 5. Risks & Bias Mitigation

**Primary Risk:** Over-rotation on Kuwaiti dialect may lead to slightly lower performance on other, less-represented Arabic dialects (e.g., Maghrebi). The model is intended for GCC-focused applications.

**Bias Mitigation Strategy:**

-   **Reduced Western Bias:** The model was trained exclusively on Arabic data, with a significant portion generated synthetically to reflect local cultural contexts. This tuning process is designed to **reduce the Western-centric sentiment and cultural biases** prevalent in large, multilingual models trained primarily on English-language internet data.
-   **Data Balancing:** While prioritizing Kuwaiti/GCC dialects, the seed datasets (like QADI) include a wide range of Arabic dialects, preventing severe performance degradation on out-of-domain dialects.
-   **Transparency:** All training data sources and generation prompts are documented in the `data_distillation/` directory to allow for full auditability of the data pipeline.

---

## 6. Ethical Considerations

-   The model should not be used for surveillance or to make final, automated decisions about individuals without human oversight.
-   The PII detection capability is a tool to *aid* compliance officers, not replace them. All redaction decisions in sensitive contexts should be reviewed by a human.
-   The Sharia-compliance filtering is based on a defined set of labels and should be implemented as part of a broader content moderation policy that includes human review and appeals.

---

*This Model Card provides a transparent overview of Manara-Annotate's capabilities, limitations, and intended use, in accordance with the principles of the Kuwait Declaration on Responsible AI.*
