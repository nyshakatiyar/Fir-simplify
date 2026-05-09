# FIR-Simplify 🇮🇳⚖️

**Bridging the Justice Gap with Multilingual LLM-Powered Citizen Understanding of Indian Police Reports**

[![IEEE Research](https://img.shields.io/badge/Target-IEEE_Access-blue)](https://ieeeaccess.ieee.org/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-green)](https://python.org)
[![Gemini 2.0](https://img.shields.io/badge/LLM-Gemini_2.0-orange)](https://ai.google.dev)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)
[![HuggingFace](https://img.shields.io/badge/Demo-HuggingFace_Spaces-pink)](https://huggingface.co/spaces/Nyshakatiyar/Firsimplify)
---

## 📌 Problem

Over 60 lakh FIRs (First Information Reports) are filed in India every year. Yet **80%+ of citizens cannot understand their own FIR** — written in dense legal jargon, IPC section references, and code-mixed Hindi-English that even educated citizens struggle to interpret.

No NLP system existed to address this. **FIR-Simplify is the first.**

---

## 🎯 What It Does

FIR-Simplify takes a raw FIR and produces:

| Output | Description |
|--------|-------------|
| 🏘️ **Village (Class 6)** | Max 10 words/sentence, zero legal terms |
| 🏙️ **Urban (Class 10)** | Simple English, common legal terms explained |
| 🎓 **Educated (Graduate)** | Professional English, all IPC sections with punishments |
| ⚖️ **IPC Explanations** | Plain-language explanation of every charge cited |
| 🔍 **Entity Extraction** | Who is accused, victim, where, when, what weapon |

---

## 🏆 Research Contributions

1. **FIR-Corpus-India** — First publicly released FIR text dataset (203 FIRs)
2. **First FIR NLP system** — No prior work targets citizen-facing FIR comprehension
3. **RAG-IPC Explainer** — ChromaDB-backed retrieval, zero hallucination on legal definitions
4. **3-Level Literacy Control** — Sentence length and vocabulary controlled per literacy level
5. **Code-Mixed Preprocessing** — Handles Hinglish FIRs via IndicNLP + IndicXlit
6. **Multilingual Output** — IndicTrans2 translation to 22 Indian languages

---

## 📊 Results

| Level | Flesch Ease | FK Grade | Avg Sent Length | BERTScore F1 |
|-------|------------|----------|-----------------|--------------|
| Original | 45.60 | 14.32 | 30.98 words | — |
| **Village** | **90.98** ↑100% | **2.78** ↓80% | **8.30** ↓73% | 0.6246 |
| Urban | 75.51 | 5.83 | 9.40 | 0.6809 |
| Educated | 56.81 | 8.84 | 10.00 | 0.6826 |

> Original FIRs require **college-level reading (grade 14)**. Village output requires **primary school (grade 2.8)**. Meaning is preserved (BERTScore 0.62–0.68).

---

## 🗂️ Project Structure

```
fir-simplify/
├── notebooks/
│   ├── 01_data_collection.ipynb      # Phase 1: Indian Kanoon API scraping
│   ├── 02_preprocessing.ipynb        # Phase 2: Cleaning + IPC tagging
│   ├── 03_rag_knowledge_base.ipynb   # Phase 3: ChromaDB IPC explainer
│   ├── 04_ner_training.ipynb         # Phase 4: InLegalBERT fine-tuning
│   ├── 05_llm_simplification.ipynb   # Phase 5: Gemini API simplification
│   ├── 06_evaluation.ipynb           # Phase 6: ROUGE, BERTScore, Flesch
│   └── 07_demo.ipynb                 # Phase 7: Gradio demo launch
├── src/
│   ├── scraper_v2.py                 # Indian Kanoon API scraper
│   ├── preprocessor.py               # Preprocessing pipeline
│   ├── rag_explainer.py              # RAG IPC knowledge base
│   ├── ner_model.py                  # InLegalBERT NER training + inference
│   ├── simplifier.py                 # Gemini simplification pipeline
│   └── evaluator.py                  # All evaluation metrics
├── demo/
│   └── app.py                        # Gradio demo UI
├── data/
│   └── ipc_knowledge_base/           # 50+ IPC/BNS section entries (JSON)
├── results/
│   ├── evaluation_table.csv          # Paper Table 2
│   └── readability_chart.png         # Paper Figure 2
├── docs/
│   └── ieee_paper_draft.md           # Complete IEEE paper draft
├── requirements.txt
└── README.md
```

---

## ⚙️ Pipeline

```
Raw FIR Text
    │
    ▼
[Stage 1] Preprocessing
    HTML clean · IPC regex tag · Code-mix detect · IndicNLP normalize
    │
    ▼
[Stage 2] Legal NER — InLegalBERT
    ACCUSED · VICTIM · LOCATION · DATE_TIME · IPC_SECTION · WEAPON · POLICE_STATION
    │
    ▼
[Stage 3] RAG IPC Explainer — ChromaDB
    Exact match → Semantic fallback → Safe disclaimer (never hallucinate)
    │
    ▼
[Stage 4] LLM Simplification — Gemini 2.0
    System prompt + Literacy level + Few-shot + RAG context → 3 outputs
    │
    ▼
[Stage 5] Multilingual Translation — IndicTrans2
    Tamil · Telugu · Kannada · Bengali · Marathi (22 languages supported)
    │
    ▼
Citizen-readable output
```

---

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/fir-simplify.git
cd fir-simplify
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Set up API keys
```bash
# Indian Kanoon API token (get free at api.indiankanoon.org)
export IK_API_TOKEN="your_token_here"

# Gemini API key (get free at aistudio.google.com/app/apikey)
export GEMINI_API_KEY="your_key_here"
```

### 4. Run the Gradio demo
```bash
cd demo
GEMINI_API_KEY=your_key python app.py
```

### 5. Or run in Google Colab
Open notebooks in order: `01` → `02` → `03` → `04` → `05` → `06` → `07`

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Data collection | Indian Kanoon API, requests, BeautifulSoup |
| Preprocessing | IndicNLP Library, AI4Bharat IndicXlit, regex |
| RAG Knowledge Base | ChromaDB, LangChain, sentence-transformers |
| NER Model | law-ai/InLegalBERT (110M params), HuggingFace Transformers |
| LLM Simplification | Gemini 2.0 Flash, structured few-shot prompting |
| Translation | AI4Bharat IndicTrans2 (22 Indian languages) |
| Evaluation | rouge-score, bert-score, textstat |
| Demo | Gradio, HuggingFace Spaces |
| Compute | Google Colab T4 GPU |

---

## 📦 Dataset

**FIR-Corpus-India** — 203 FIRs collected via the Indian Kanoon API

| Statistic | Value |
|-----------|-------|
| Total FIRs | 203 |
| Crime categories | 10+ |
| IPC sections covered | 50+ |
| Source | Indian Kanoon court judgements |
| Collection method | Official API (api.indiankanoon.org) |

Download: [HuggingFace Datasets](https://huggingface.co/datasets/YOUR_USERNAME/fir-corpus-india) *(coming soon)*

---

## 📄 Citation

If you use this work, please cite:

```bibtex
@article{firsimplify2025,
  title     = {FIR-Simplify: A Multilingual LLM Framework for Citizen-Centric
               Simplification of First Information Reports with Legal Entity
               Extraction and Explainability},
  author    = {Your Name and Teammate Name},
  journal   = {IEEE Access},
  year      = {2025},
  note      = {Under review}
}
```

---

## 🗺️ Roadmap

- [ ] Full 203-FIR evaluation (pending API quota upgrade)
- [ ] Gold-standard NER annotation by law students
- [ ] Human comprehension study with real FIR recipients
- [ ] WhatsApp bot deployment for legal aid organizations
- [ ] Audio output (TTS) for illiterate citizens
- [ ] Multilingual FIR collection from state police portals

---

## 📜 License

MIT License — see [LICENSE](LICENSE)

---

## 🙏 Acknowledgements

- [Indian Kanoon](https://indiankanoon.org) for the official API
- [AI4Bharat](https://ai4bharat.org) for IndicTrans2 and IndicXlit
- [Law AI](https://huggingface.co/law-ai) for InLegalBERT
- [Google](https://ai.google.dev) for Gemini 2.0 API free tier

---

*Built as part of a GenAI course IEEE research project.*
