# ============================================================
# FIR-Simplify | Phase 4 — ner_model.py
#
# Fine-tunes InLegalBERT for Named Entity Recognition on FIR text.
#
# Entity types:
#   ACCUSED       : person charged with the crime
#   VICTIM        : person who suffered the crime
#   LOCATION      : place where crime occurred
#   DATE_TIME     : when the crime occurred
#   IPC_SECTION   : legal section cited (e.g. "Section 302")
#   WEAPON        : weapon/instrument used
#   POLICE_STATION: police station where FIR was filed
#   COMPLAINANT   : person who filed the FIR
#
# Since we have no manually annotated NER data yet,
# Phase 4A uses rule-based auto-annotation to create
# silver-standard training data, then fine-tunes on it.
# This is standard practice in low-resource NLP papers.
#
# Input : data/processed/firs_with_rag.jsonl
# Output: models/ner_model/ + data/annotated/firs_ner.jsonl
# ============================================================

import os
import re
import json
import logging
import numpy as np
from pathlib import Path
from datetime import datetime

# ── Logging ──────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(
            "/content/drive/MyDrive/fir_simplify/logs/ner.log"
        ),
    ],
)
log = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────
BASE         = Path("/content/drive/MyDrive/fir_simplify")
RAG_FILE     = BASE / "data/processed/firs_with_rag.jsonl"
ANNOT_FILE   = BASE / "data/annotated/firs_ner.jsonl"
MODEL_DIR    = BASE / "models/ner_model"
RESULTS_DIR  = BASE / "results"

# ── NER labels ────────────────────────────────────────────────
# BIO tagging scheme: B- = beginning, I- = inside, O = outside
LABEL_LIST = [
    "O",
    "B-ACCUSED",    "I-ACCUSED",
    "B-VICTIM",     "I-VICTIM",
    "B-LOCATION",   "I-LOCATION",
    "B-DATE_TIME",  "I-DATE_TIME",
    "B-IPC_SECTION","I-IPC_SECTION",
    "B-WEAPON",     "I-WEAPON",
    "B-POLICE_STATION", "I-POLICE_STATION",
    "B-COMPLAINANT","I-COMPLAINANT",
]
LABEL2ID = {l: i for i, l in enumerate(LABEL_LIST)}
ID2LABEL = {i: l for i, l in enumerate(LABEL_LIST)}

# ── Rule-based auto-annotator ─────────────────────────────────
# Creates silver-standard NER labels using regex patterns.
# Good enough for training an initial model.

# Patterns for each entity type
NER_PATTERNS = {
    "IPC_SECTION": re.compile(
        r'\b(?:Section|Sec\.?|IPC|BNS|u/s|under\s+section)\s*\d{1,3}[A-Z]?'
        r'(?:\s*/\s*\d{1,3}[A-Z]?)*',
        re.IGNORECASE
    ),
    "DATE_TIME": re.compile(
        r'\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}'          # DD/MM/YYYY
        r'|\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\w*\s+\d{4}'
        r'|\d{1,2}:\d{2}\s*(?:AM|PM|am|pm)?'            # time
        r'|(?:morning|evening|night|midnight|afternoon)'  # time of day
        r'|(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)'
        r')',
        re.IGNORECASE
    ),
    "POLICE_STATION": re.compile(
        r'(?:Police\s+Station|P\.S\.|PS|Thana|Thane)\s+[A-Z][a-zA-Z\s]{2,30}',
        re.IGNORECASE
    ),
    "WEAPON": re.compile(
        r'\b(?:knife|dagger|rod|lathi|iron\s+rod|stick|gun|pistol|rifle|'
        r'revolver|sword|axe|acid|kerosene|petrol|rope|stone|brick|'
        r'country\s+made\s+pistol|country\s+made\s+gun|country\s+made\s+weapon|'
        r'sharp\s+weapon|blunt\s+weapon|deadly\s+weapon|firearm)\b',
        re.IGNORECASE
    ),
    "ACCUSED": re.compile(
        r'(?:accused|A-\d+|appellant|convict|suspect|'
        r'(?:the\s+)?(?:accused|defendant)\s+(?:no\.?\s*)?\d*)\s+'
        r'(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3})',
        re.IGNORECASE
    ),
    "VICTIM": re.compile(
        r'(?:victim|deceased|complainant|informant|injured|'
        r'prosecutrix)\s+(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3})',
        re.IGNORECASE
    ),
    "COMPLAINANT": re.compile(
        r'(?:complainant|informant|PW-\d+|PW\s+\d+)\s+'
        r'(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3})',
        re.IGNORECASE
    ),
    "LOCATION": re.compile(
        r'(?:at|near|in|from|village|town|district|city|road|street|'
        r'mohalla|colony|nagar|pur|ganj)\s+'
        r'(?:[A-Z][a-zA-Z\s]{2,30}?)(?=[,.]|\s+(?:on|at|where|when|the|a\b))',
        re.IGNORECASE
    ),
}


def auto_annotate(text):
    """
    Apply rule-based patterns to create BIO NER annotations.
    Returns list of (start, end, label) spans.
    """
    spans = []

    for entity_type, pattern in NER_PATTERNS.items():
        for match in pattern.finditer(text):
            # Avoid overlapping spans
            overlap = any(
                not (match.end() <= s[0] or match.start() >= s[1])
                for s in spans
            )
            if not overlap:
                spans.append((match.start(), match.end(), entity_type))

    # Sort by start position
    spans.sort(key=lambda x: x[0])
    return spans


def spans_to_bio(text, spans, tokenizer):
    """
    Convert character-level spans to BIO token labels.
    Uses the tokenizer's offset mapping.
    """
    encoding = tokenizer(
        text,
        truncation=True,
        max_length=512,
        return_offsets_mapping=True,
        padding='max_length',
    )

    offset_mapping = encoding['offset_mapping']
    labels = ['O'] * len(offset_mapping)

    for start_char, end_char, entity_type in spans:
        first_token = True
        for idx, (tok_start, tok_end) in enumerate(offset_mapping):
            # Skip special tokens (CLS, SEP, PAD)
            if tok_start == tok_end == 0:
                continue
            # Check if this token is within the entity span
            if tok_start >= start_char and tok_end <= end_char:
                if first_token:
                    labels[idx] = f"B-{entity_type}"
                    first_token = False
                else:
                    labels[idx] = f"I-{entity_type}"

    # Convert labels to IDs
    label_ids = []
    for idx, (tok_start, tok_end) in enumerate(offset_mapping):
        if tok_start == tok_end == 0:
            label_ids.append(-100)  # ignore special tokens in loss
        else:
            label_ids.append(LABEL2ID.get(labels[idx], 0))

    return {
        'input_ids':      encoding['input_ids'],
        'attention_mask': encoding['attention_mask'],
        'labels':         label_ids,
    }


# ── Dataset builder ───────────────────────────────────────────

def build_ner_dataset(tokenizer):
    """
    Load FIRs, auto-annotate them, tokenize with BIO labels.
    Returns train/dev/test splits as HuggingFace Dataset.
    """
    from datasets import Dataset

    log.info("Building NER dataset from FIRs...")

    records = []
    with open(RAG_FILE, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    log.info(f"Loaded {len(records)} FIRs")

    # Auto-annotate each FIR
    tokenized = []
    skipped   = 0

    for r in records:
        text = r.get('clean_text', '')
        if not text or len(text.split()) < 20:
            skipped += 1
            continue

        # Get silver-standard spans
        spans = auto_annotate(text)

        # Tokenize with BIO labels
        try:
            encoded = spans_to_bio(text, spans, tokenizer)
            encoded['fir_id'] = r['fir_id']
            tokenized.append(encoded)
        except Exception as e:
            log.warning(f"Tokenization failed for {r['fir_id']}: {e}")
            skipped += 1

    log.info(f"Tokenized: {len(tokenized)} records | Skipped: {skipped}")

    # Save annotated records for inspection
    ANNOT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(ANNOT_FILE, 'w', encoding='utf-8') as f:
        for r in records:
            spans = auto_annotate(r.get('clean_text', ''))
            r['ner_spans'] = [
                {"start": s, "end": e, "label": l}
                for s, e, l in spans
            ]
            f.write(json.dumps(r, ensure_ascii=False) + '\n')

    log.info(f"Annotated JSONL saved: {ANNOT_FILE}")

    # Train / dev / test split — 70/15/15
    total  = len(tokenized)
    n_train = int(total * 0.70)
    n_dev   = int(total * 0.15)

    train_data = tokenized[:n_train]
    dev_data   = tokenized[n_train:n_train + n_dev]
    test_data  = tokenized[n_train + n_dev:]

    log.info(f"Split → Train: {len(train_data)} | Dev: {len(dev_data)} | Test: {len(test_data)}")

    def to_dataset(data):
        return Dataset.from_dict({
            'input_ids':      [d['input_ids']      for d in data],
            'attention_mask': [d['attention_mask']  for d in data],
            'labels':         [d['labels']          for d in data],
        })

    return to_dataset(train_data), to_dataset(dev_data), to_dataset(test_data)


# ── Model training ────────────────────────────────────────────

def train_ner_model():
    """
    Fine-tunes InLegalBERT for token classification (NER).
    Uses HuggingFace Trainer API.
    Runs on T4 GPU in ~15-20 minutes.
    """
    import torch
    from transformers import (
        AutoTokenizer,
        AutoModelForTokenClassification,
        TrainingArguments,
        Trainer,
        DataCollatorForTokenClassification,
    )

    log.info("="*55)
    log.info("Phase 4 — NER Model Training")
    log.info("="*55)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info(f"Device: {device}")

    # Load InLegalBERT tokenizer + model
    MODEL_NAME = "law-ai/InLegalBERT"
    log.info(f"Loading {MODEL_NAME}...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForTokenClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABEL_LIST),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        ignore_mismatched_sizes=True,
    )
    model.to(device)
    log.info(f"Model loaded. Parameters: {model.num_parameters():,}")

    # Build dataset
    train_ds, dev_ds, test_ds = build_ner_dataset(tokenizer)

    # Data collator handles padding
    data_collator = DataCollatorForTokenClassification(
        tokenizer=tokenizer,
        padding=True,
    )

    # Training arguments
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(MODEL_DIR),
        num_train_epochs=5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        learning_rate=2e-5,
        weight_decay=0.01,
        warmup_ratio=0.1,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_f1",
        logging_dir=str(BASE / "logs"),
        logging_steps=10,
        save_total_limit=2,
        fp16=torch.cuda.is_available(),   # faster on GPU
        report_to="none",                 # disable wandb for now
    )

    # Metrics using seqeval
    def compute_metrics(eval_preds):
        from seqeval.metrics import (
            classification_report,
            f1_score,
            precision_score,
            recall_score,
        )

        logits, label_ids = eval_preds
        predictions = np.argmax(logits, axis=2)

        true_labels = []
        pred_labels = []

        for pred_seq, label_seq in zip(predictions, label_ids):
            true_seq = []
            pred_seq_clean = []
            for p, l in zip(pred_seq, label_seq):
                if l == -100:   # skip special tokens
                    continue
                true_seq.append(ID2LABEL[l])
                pred_seq_clean.append(ID2LABEL[p])
            true_labels.append(true_seq)
            pred_labels.append(pred_seq_clean)

        return {
            "f1":        f1_score(true_labels, pred_labels),
            "precision": precision_score(true_labels, pred_labels),
            "recall":    recall_score(true_labels, pred_labels),
        }

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    # Train
    log.info("Starting training...")
    train_result = trainer.train()
    log.info(f"Training complete. Loss: {train_result.training_loss:.4f}")

    # Evaluate on test set
    log.info("Evaluating on test set...")
    test_results = trainer.evaluate(test_ds)
    log.info(f"Test results: {test_results}")

    # Save results for paper
    results_path = RESULTS_DIR / "ner_results.json"
    with open(results_path, 'w') as f:
        json.dump({
            "test_f1":        test_results.get("eval_f1", 0),
            "test_precision": test_results.get("eval_precision", 0),
            "test_recall":    test_results.get("eval_recall", 0),
            "train_loss":     train_result.training_loss,
            "model":          MODEL_NAME,
            "epochs":         5,
            "trained_at":     datetime.now().isoformat(),
        }, f, indent=2)

    log.info(f"Results saved: {results_path}")

    # Save final model
    trainer.save_model(str(MODEL_DIR))
    tokenizer.save_pretrained(str(MODEL_DIR))
    log.info(f"Model saved: {MODEL_DIR}")

    print("\n" + "="*55)
    print("  NER Training Complete")
    print("="*55)
    print(f"  F1 Score  : {test_results.get('eval_f1', 0):.4f}")
    print(f"  Precision : {test_results.get('eval_precision', 0):.4f}")
    print(f"  Recall    : {test_results.get('eval_recall', 0):.4f}")
    print(f"  Model saved to: {MODEL_DIR}")
    print("="*55)

    return trainer, tokenizer


# ── Inference function ────────────────────────────────────────

def extract_entities(text, model=None, tokenizer=None, model_dir=None):
    """
    Run NER inference on a FIR text.
    Returns list of extracted entities with their types.
    Call this from the demo / evaluation pipeline.
    """
    import torch
    from transformers import (
        AutoTokenizer,
        AutoModelForTokenClassification,
        pipeline,
    )

    if model is None or tokenizer is None:
        load_path = str(model_dir or MODEL_DIR)
        log.info(f"Loading NER model from {load_path}...")
        tokenizer = AutoTokenizer.from_pretrained(load_path)
        model = AutoModelForTokenClassification.from_pretrained(load_path)

    ner_pipeline = pipeline(
        "ner",
        model=model,
        tokenizer=tokenizer,
        aggregation_strategy="simple",
        device=0 if torch.cuda.is_available() else -1,
    )

    results = ner_pipeline(text[:512])

    # Clean and structure output
    entities = []
    for r in results:
        if r['score'] > 0.6:   # confidence threshold
            entities.append({
                "text":  r['word'],
                "label": r['entity_group'],
                "score": round(r['score'], 3),
            })

    return entities


def demo_ner(text):
    """Quick demo — extract entities from any FIR text."""
    entities = extract_entities(text)

    print("\nExtracted Entities:")
    print("-" * 40)
    if not entities:
        print("No entities found.")
    else:
        for e in entities:
            print(f"  [{e['label']:18}] {e['text']}  (conf: {e['score']})")
    print("-" * 40)
    return entities


if __name__ == "__main__":
    train_ner_model()
