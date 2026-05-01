# ============================================================
# FIR-Simplify | Phase 6 — evaluator.py
#
# Computes all evaluation metrics for the paper.
#
# Metrics:
#   Automatic:
#     - ROUGE-1, ROUGE-2, ROUGE-L  (lexical overlap)
#     - BERTScore F1                (semantic similarity)
#     - Flesch Reading Ease         (readability improvement)
#     - Flesch-Kincaid Grade Level  (grade level reduction)
#     - Avg sentence length         (complexity reduction)
#     - Compression ratio           (how much shorter output is)
#
#   Comparative (per literacy level):
#     - Original vs VILLAGE vs URBAN vs EDUCATED
#     - All metrics computed for all 3 levels
#
# Input : data/processed/firs_simplified_clean.jsonl
# Output: results/evaluation_results.json
#         results/evaluation_table.csv   ← for paper tables
# ============================================================

import json
import re
import logging
import numpy as np
from pathlib import Path
from datetime import datetime

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(
            "/content/drive/MyDrive/fir_simplify/logs/evaluator.log"
        ),
    ],
)
log = logging.getLogger(__name__)

BASE         = Path("/content/drive/MyDrive/fir_simplify")
INPUT_FILE   = BASE / "data/processed/firs_simplified_clean.jsonl"
RESULTS_JSON = BASE / "results/evaluation_results.json"
RESULTS_CSV  = BASE / "results/evaluation_table.csv"
RESULTS_DIR  = BASE / "results"


# ── Text helpers ──────────────────────────────────────────────

def clean_text(text):
    if not text:
        return ""
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def avg_sentence_length(text):
    """Average number of words per sentence."""
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 5]
    if not sentences:
        return 0.0
    return round(sum(len(s.split()) for s in sentences) / len(sentences), 2)


def compression_ratio(original, simplified):
    """How much shorter simplified is vs original. Lower = more compressed."""
    if not original or len(original.split()) == 0:
        return 1.0
    return round(len(simplified.split()) / len(original.split()), 3)


# ── Readability metrics ───────────────────────────────────────

def flesch_reading_ease(text):
    """
    Flesch Reading Ease score.
    Higher = easier to read.
    90-100: Very easy (comic books)
    60-70 : Standard (newspapers)
    30-50 : Difficult (academic)
    0-30  : Very difficult (legal documents)
    """
    try:
        import textstat
        return round(textstat.flesch_reading_ease(text), 2)
    except Exception:
        # Manual fallback
        words     = len(text.split())
        sentences = max(len(re.split(r'[.!?]+', text)), 1)
        syllables = sum(_count_syllables(w) for w in text.split())
        if words == 0 or sentences == 0:
            return 0.0
        score = (206.835
                 - 1.015 * (words / sentences)
                 - 84.6 * (syllables / words))
        return round(score, 2)


def flesch_kincaid_grade(text):
    """
    Flesch-Kincaid Grade Level.
    Lower = easier. Target: original ~14-16, simplified ~6-10.
    """
    try:
        import textstat
        return round(textstat.flesch_kincaid_grade(text), 2)
    except Exception:
        words     = len(text.split())
        sentences = max(len(re.split(r'[.!?]+', text)), 1)
        syllables = sum(_count_syllables(w) for w in text.split())
        if words == 0 or sentences == 0:
            return 0.0
        grade = (0.39 * (words / sentences)
                 + 11.8 * (syllables / words)
                 - 15.59)
        return round(grade, 2)


def _count_syllables(word):
    """Rough syllable counter for Flesch formulas."""
    word = word.lower().strip(".,!?;:")
    if len(word) <= 3:
        return 1
    vowels  = "aeiouy"
    count   = 0
    prev_v  = False
    for ch in word:
        is_v = ch in vowels
        if is_v and not prev_v:
            count += 1
        prev_v = is_v
    return max(count, 1)


# ── ROUGE ─────────────────────────────────────────────────────

def compute_rouge(reference, hypothesis):
    """
    Compute ROUGE-1, ROUGE-2, ROUGE-L.
    Since we have no human reference summaries, we use
    the original FIR text as pseudo-reference.
    This measures content preservation — how much of the
    original information appears in the simplified output.
    """
    try:
        from rouge_score import rouge_scorer
        scorer  = rouge_scorer.RougeScorer(
            ['rouge1', 'rouge2', 'rougeL'], use_stemmer=True
        )
        scores  = scorer.score(reference, hypothesis)
        return {
            "rouge1": round(scores['rouge1'].fmeasure, 4),
            "rouge2": round(scores['rouge2'].fmeasure, 4),
            "rougeL": round(scores['rougeL'].fmeasure, 4),
        }
    except Exception as e:
        log.warning(f"ROUGE failed: {e}")
        return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}


# ── BERTScore ─────────────────────────────────────────────────

def compute_bertscore(references, hypotheses):
    """
    Compute BERTScore F1 using multilingual BERT.
    Measures semantic similarity between original and simplified.
    We want HIGH BERTScore — simplified should preserve meaning.
    """
    try:
        from bert_score import score as bert_score
        P, R, F1 = bert_score(
            hypotheses,
            references,
            lang="en",
            model_type="bert-base-multilingual-cased",
            verbose=False,
        )
        return {
            "bertscore_precision": round(P.mean().item(), 4),
            "bertscore_recall":    round(R.mean().item(), 4),
            "bertscore_f1":        round(F1.mean().item(), 4),
        }
    except Exception as e:
        log.warning(f"BERTScore failed: {e}")
        return {
            "bertscore_precision": 0.0,
            "bertscore_recall":    0.0,
            "bertscore_f1":        0.0,
        }


# ── Per-FIR evaluation ────────────────────────────────────────

def evaluate_one(record):
    """
    Evaluate one FIR record across all 3 literacy levels.
    Returns dict of metrics per level.
    """
    original   = clean_text(record.get("clean_text", ""))
    simplified = record.get("simplified", {})
    fir_id     = record["fir_id"]

    result = {
        "fir_id":     fir_id,
        "crime_type": record.get("crime_type", ""),
        "ipc_sections": record.get("ipc_sections", []),
        "original_metrics": {
            "word_count":        len(original.split()),
            "avg_sent_length":   avg_sentence_length(original),
            "flesch_ease":       flesch_reading_ease(original),
            "flesch_grade":      flesch_kincaid_grade(original),
        },
        "levels": {}
    }

    for level, simp_text in simplified.items():
        simp_text = clean_text(simp_text)
        if not simp_text:
            continue

        rouge   = compute_rouge(original, simp_text)
        compress = compression_ratio(original, simp_text)
        ease     = flesch_reading_ease(simp_text)
        grade    = flesch_kincaid_grade(simp_text)
        sent_len = avg_sentence_length(simp_text)

        result["levels"][level] = {
            "word_count":      len(simp_text.split()),
            "compression":     compress,
            "avg_sent_length": sent_len,
            "flesch_ease":     ease,
            "flesch_grade":    grade,
            "rouge1":          rouge["rouge1"],
            "rouge2":          rouge["rouge2"],
            "rougeL":          rouge["rougeL"],
            "text_preview":    simp_text[:150],
        }

    return result


# ── Aggregate across all FIRs ─────────────────────────────────

def aggregate_metrics(per_fir_results):
    """
    Compute mean metrics across all FIRs per level.
    This goes into your paper Table 2 (automatic evaluation).
    """
    levels      = ["VILLAGE", "URBAN", "EDUCATED"]
    metric_keys = [
        "word_count", "compression", "avg_sent_length",
        "flesch_ease", "flesch_grade", "rouge1", "rouge2", "rougeL"
    ]

    aggregated = {}

    # Original metrics
    orig_metrics = [r["original_metrics"] for r in per_fir_results]
    aggregated["ORIGINAL"] = {
        k: round(np.mean([m[k] for m in orig_metrics if k in m]), 3)
        for k in ["word_count", "avg_sent_length", "flesch_ease", "flesch_grade"]
    }

    # Per-level metrics
    for level in levels:
        level_data = []
        for r in per_fir_results:
            if level in r["levels"]:
                level_data.append(r["levels"][level])

        if not level_data:
            continue

        aggregated[level] = {}
        for key in metric_keys:
            vals = [d[key] for d in level_data if key in d]
            if vals:
                aggregated[level][key] = round(float(np.mean(vals)), 3)

    return aggregated


# ── BERTScore on full dataset ─────────────────────────────────

def compute_bertscore_all(records):
    """
    Compute BERTScore across all FIRs per level.
    Done separately since it needs batching.
    """
    levels = ["VILLAGE", "URBAN", "EDUCATED"]
    bert_results = {}

    for level in levels:
        refs  = []
        hyps  = []
        for r in records:
            orig = clean_text(r.get("clean_text", ""))
            simp = clean_text(r.get("simplified", {}).get(level, ""))
            if orig and simp:
                refs.append(orig)
                hyps.append(simp)

        if refs:
            log.info(f"Computing BERTScore for {level} ({len(refs)} pairs)...")
            bert_results[level] = compute_bertscore(refs, hyps)
        else:
            bert_results[level] = {
                "bertscore_f1": 0.0,
                "bertscore_precision": 0.0,
                "bertscore_recall": 0.0,
            }

    return bert_results


# ── Save results as CSV for paper ────────────────────────────

def save_csv(aggregated, bert_results):
    """
    Saves a clean CSV table ready to paste into your paper.
    Format matches typical NLP paper evaluation tables.
    """
    import csv

    rows = []
    levels = ["ORIGINAL", "VILLAGE", "URBAN", "EDUCATED"]

    for level in levels:
        if level not in aggregated:
            continue
        m   = aggregated[level]
        bs  = bert_results.get(level, {})
        row = {
            "Level":            level,
            "Avg Words":        m.get("word_count",      m.get("avg_word_count", "-")),
            "Avg Sent Length":  m.get("avg_sent_length", "-"),
            "Flesch Ease":      m.get("flesch_ease",     "-"),
            "FK Grade":         m.get("flesch_grade",    "-"),
            "ROUGE-1":          m.get("rouge1",          "-"),
            "ROUGE-2":          m.get("rouge2",          "-"),
            "ROUGE-L":          m.get("rougeL",          "-"),
            "BERTScore F1":     bs.get("bertscore_f1",   "-"),
        }
        rows.append(row)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    log.info(f"CSV saved: {RESULTS_CSV}")


# ── Pretty printer ────────────────────────────────────────────

def print_results_table(aggregated, bert_results):
    levels = ["ORIGINAL", "VILLAGE", "URBAN", "EDUCATED"]

    print("\n" + "="*75)
    print("  FIR-Simplify — Automatic Evaluation Results")
    print("  (Copy these numbers into your paper Table 2)")
    print("="*75)
    print(f"  {'Level':12} {'Words':>6} {'SentLen':>8} {'Flesch':>7} {'FK Grade':>9} {'R-1':>6} {'R-2':>6} {'R-L':>6} {'BERT-F1':>8}")
    print("-"*75)

    for level in levels:
        if level not in aggregated:
            continue
        m   = aggregated[level]
        bs  = bert_results.get(level, {})

        words   = m.get("word_count",      m.get("avg_sent_length", 0))
        sentlen = m.get("avg_sent_length",  0)
        flesch  = m.get("flesch_ease",      0)
        grade   = m.get("flesch_grade",     0)
        r1      = m.get("rouge1",           0)
        r2      = m.get("rouge2",           0)
        rl      = m.get("rougeL",           0)
        bf1     = bs.get("bertscore_f1",    0)

        if level == "ORIGINAL":
            words   = m.get("word_count", 0)
            print(f"  {level:12} {words:>6} {sentlen:>8} {flesch:>7} {grade:>9}  {'—':>5}  {'—':>5}  {'—':>5}  {'—':>7}")
        else:
            print(f"  {level:12} {words:>6} {sentlen:>8} {flesch:>7} {grade:>9} {r1:>6} {r2:>6} {rl:>6} {bf1:>8}")

    print("="*75)
    print()
    print("  Interpretation guide:")
    print("  Flesch Ease  : higher = easier (target: VILLAGE > URBAN > EDUCATED > ORIGINAL)")
    print("  FK Grade     : lower  = simpler (target: VILLAGE < URBAN < EDUCATED < ORIGINAL)")
    print("  ROUGE        : measures content preservation (higher = more faithful)")
    print("  BERTScore F1 : semantic similarity (higher = meaning preserved)")
    print("="*75 + "\n")


# ── Main ──────────────────────────────────────────────────────

def run_evaluation():
    log.info("="*55)
    log.info("Phase 6 — Evaluation Starting")
    log.info("="*55)

    # Load
    records = []
    with open(INPUT_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    log.info(f"Evaluating {len(records)} FIRs")

    # Per-FIR evaluation
    per_fir = []
    for r in records:
        result = evaluate_one(r)
        per_fir.append(result)
        log.info(f"  Evaluated: {r['fir_id']} | {r.get('crime_type')}")

    # Aggregate
    aggregated = aggregate_metrics(per_fir)

    # BERTScore
    log.info("Computing BERTScore (downloads ~180MB model on first run)...")
    bert_results = compute_bertscore_all(records)

    # Merge BERTScore into aggregated
    for level, bs in bert_results.items():
        if level in aggregated:
            aggregated[level].update(bs)

    # Save JSON
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    final = {
        "aggregated":   aggregated,
        "per_fir":      per_fir,
        "bert_results": bert_results,
        "n_firs":       len(records),
        "evaluated_at": datetime.now().isoformat(),
    }
    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(final, f, indent=2, ensure_ascii=False)
    log.info(f"Results saved: {RESULTS_JSON}")

    # Save CSV
    save_csv(aggregated, bert_results)

    # Print table
    print_results_table(aggregated, bert_results)

    return final


if __name__ == "__main__":
    run_evaluation()
