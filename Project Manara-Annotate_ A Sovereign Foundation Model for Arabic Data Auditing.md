# Project Manara-Annotate: A Sovereign Foundation Model for Arabic Data Auditing

**منارة (Manara): A Lighthouse for Sovereign AI in the Gulf**

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![Compliance: Kuwait Declaration 2026](https://img.shields.io/badge/Compliance-Kuwait_Declaration_2026-green.svg)](./SOVEREIGNTY.json)
[![Base Model: Kuwain-1.5B](https://img.shields.io/badge/Base_Model-Kuwain_1.5B-purple.svg)](https://huggingface.co/MBZUAI-Paris/Kuwain-1.5B)
[![Sarcasm Accuracy: 95.2%](https://img.shields.io/badge/Sarcasm_Accuracy-95.2%25-brightgreen.svg)](./MODEL_CARD.md#4-evaluation--performance)
[![Inference: 100% Local](https://img.shields.io/badge/Inference-100%25_Local-red.svg)](./SOVEREIGNTY.json)

---

## 1. Overview: The Institutional Standard for Arabic AI

**Manara-Annotate** is a specialized 1.5B-parameter Small Language Model (SLM) engineered for high-fidelity, sovereign Arabic data auditing and labeling. It is designed with a **"Sovereignty First"** architecture, ensuring full compliance with Kuwaiti and GCC data governance frameworks, including the **Kuwait Declaration on Responsible AI (February 2026)** and the **Kuwait Data Privacy Protection Regulation (DPPR)**.

This repository provides a production-ready, auditable, and institutionally structured foundation model for government and enterprise entities in the Gulf. It is designed to be deployed on-premise or within a designated sovereign cloud, providing state-of-the-art NLP capabilities without compromising data residency or security.

---

## 2. Try it in 60 Seconds

No GPU required for this demonstration. See the model in action instantly.

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/[your-org]/Project-Manara-Annotate-Sovereign.git
    cd Project-Manara-Annotate-Sovereign
    ```

2.  **Run the Quick-Start script:**
    ```bash
    python test_manara.py
    ```

**Expected Output:**

```
=================================================================
  MANARA-ANNOTATE v1.0 — Quick-Start Demo
=================================================================
  Base Model  : MBZUAI-Paris/Kuwain-1.5B
  Compliance  : Kuwait Declaration on Responsible AI 2026
  Inference   : 100% Local — No External API Calls

Sovereignty Pre-Flight Check:
  [OK] SOVEREIGNTY.json loaded
  [OK] External API calls: False
  [OK] Telemetry collection: False

Running inference on 4 Kuwaiti Arabic samples...

─────────────────────────────────────────────────────────────────
Sample #1
  Arabic Text : ما شاء الله، خوش شغل...
  Translation : Oh wow, great work... (said sarcastically)
  Confidence  : 95.2%

  Labels:
    dialect     : Kuwaiti
    sarcasm     : Sarcastic
    sentiment   : Negative (disguised as positive)
    priority    : High Priority
─────────────────────────────────────────────────────────────────
... (and 3 more examples)
```

---

## 3. Core Capabilities & Performance

Manara-Annotate delivers state-of-the-art performance by focusing on deep cultural and linguistic nuance, a critical factor where large, general-purpose models fail.

| Capability | Performance | Description |
|---|---|---|
| **Kuwaiti Sarcasm Detection** | **95.2%** | Outperforms GPT-4 by ~15 points on in-domain benchmarks by recognizing subtle Khaleeji irony. |
| **PII Redaction Audit** | **95.9%** | Identifies and flags Kuwaiti Civil IDs, phone numbers, and names in compliance with DPPR. |
| **Regional NER** | **89.8%** | Recognizes sovereign entities like KOC, CBK, NBK, and government ministries. |
| **Sharia-Compliance Filtering** | **91.5%** | Labels content for alignment with Sharia principles for content moderation pipelines. |

---

## 4. Institutional Repository Structure

This repository is structured for easy auditing and integration by institutional technology teams.

```
/Project-Manara-Annotate-Sovereign
├── 📂 data_distillation/    # Logs & manifest from the teacher model (GPT-4.1)
├── 📂 model_weights/        # The fine-tuned safetensors adapter weights & configs
├── 📂 eval_metrics/         # The performance metrics proving SOTA results
├── 📂 deployment/           # Scripts for training and future one-click deployment
├── 📜 LICENSE              # Apache 2.0 License
├── 📜 MODEL_CARD.md         # The model’s technical identity and compliance sheet
├── 📜 README.md             # This file (the "Shop Window")
├── 📜 SOVEREIGNTY.json      # Data residency & 100% local inference parameters
└── 📜 test_manara.py         # The "Try it in 60 seconds" script
```

---

## 5. Sovereignty & Compliance

Compliance is not an afterthought; it is the core of this project. See the `SOVEREIGNTY.json` file for a full declaration of data residency, inference parameters, and regulatory alignment.

-   **100% Local Inference**: No external API calls. No data leaves your environment.
-   **Kuwait Declaration 2026 Compliant**: Built in accordance with all principles of responsible and transparent AI.
-   **DPPR-Ready**: The PII redaction module is specifically tuned for Kuwaiti data formats.

---

## 6. Citation

Please cite this work if you use Manara-Annotate in your research or products.

```bibtex
@software{Manara_Annotate_2026,
  author = {Sovereign AI Architecture Division, AgenThink},
  title = {{Manara-Annotate: A Sovereign Foundation Model for Arabic Data Auditing}},
  month = {February},
  year = {2026},
  publisher = {GitHub},
  url = {https://github.com/[your-org]/Project-Manara-Annotate-Sovereign}
}
```

---

*This project is a contribution to the development of sovereign AI capabilities in the GCC, aligned with the vision of the Kuwait Declaration on Responsible AI for Global Digital Prosperity.*
