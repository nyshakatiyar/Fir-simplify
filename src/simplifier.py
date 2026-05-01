# ============================================================
# FIR-Simplify | Phase 5 — simplifier.py
#
# Uses Google Gemini API to simplify FIR text at 3 literacy
# levels, grounded by RAG IPC explanations from Phase 3.
#
# Why Gemini API instead of local fine-tuning:
#   - 200 FIRs is too small for LoRA fine-tuning
#   - Gemini 1.5 Flash is free tier (60 req/min)
#   - Few-shot prompting on legal text outperforms
#     fine-tuned small models on small datasets
#   - Still publishable as "structured prompt-based
#     LLM simplification with RAG grounding"
#
# Input : data/processed/firs_with_rag.jsonl
# Output: data/processed/firs_simplified.jsonl
# ============================================================

import os
import re
import json
import time
import logging
from pathlib import Path
from datetime import datetime

# ── Logging ──────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(
            "/content/drive/MyDrive/fir_simplify/logs/simplifier.log"
        ),
    ],
)
log = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────
BASE        = Path("/content/drive/MyDrive/fir_simplify")
RAG_FILE    = BASE / "data/processed/firs_with_rag.jsonl"
OUTPUT_FILE = BASE / "data/processed/firs_simplified.jsonl"
CHECKPOINT  = BASE / "data/processed/simplify_checkpoint.json"

# ── Literacy levels ───────────────────────────────────────────
LITERACY_LEVELS = {
    "VILLAGE": {
        "label": "Village level (Class 6)",
        "instruction": (
            "Use very simple words only. "
            "Sentences must be short — maximum 10 words each. "
            "Avoid ALL legal terms. Use words a farmer or daily-wage worker "
            "would understand. Explain what happened, who did it, and what "
            "they are accused of. Do not use words like 'cognizable', "
            "'FIR', 'accused', 'Section', 'thereof'. "
            "Instead say: 'this person', 'the crime', 'the law says'."
        ),
    },
    "URBAN": {
        "label": "Urban level (Class 10)",
        "instruction": (
            "Use clear simple English. Sentences up to 15 words. "
            "You may use common words like 'accused', 'FIR', 'police', "
            "'arrested' but explain any IPC section in plain terms. "
            "A high school student should fully understand the output."
        ),
    },
    "EDUCATED": {
        "label": "Educated level (Graduate)",
        "instruction": (
            "Use clear professional English. You may use standard legal "
            "terminology but explain each IPC section cited. "
            "A college-educated person with no legal background should "
            "understand exactly what happened, who is accused, "
            "and what the charges mean."
        ),
    },
}

# ── Few-shot examples ─────────────────────────────────────────
FEW_SHOT_EXAMPLES = {
    "VILLAGE": """
EXAMPLE:
INPUT: "The complainant Ramesh Kumar stated that on 15/08/2023 at 10 PM, the accused Suresh Singh along with 2 unknown persons came to his house armed with iron rods and assaulted him causing grievous injuries. The accused also took away gold ornaments worth Rs. 50,000. Case under Sections 395, 323 IPC registered."
OUTPUT: On the night of 15 August 2023, three men came to Ramesh's home. They beat Ramesh badly with iron rods. They also stole gold jewellery worth 50,000 rupees. The main person is Suresh Singh. Police have written a case against them.
""",
    "URBAN": """
EXAMPLE:
INPUT: "The complainant Ramesh Kumar stated that on 15/08/2023 at 10 PM, the accused Suresh Singh along with 2 unknown persons came to his house armed with iron rods and assaulted him causing grievous injuries. The accused also took away gold ornaments worth Rs. 50,000. Case under Sections 395, 323 IPC registered."
OUTPUT: On 15 August 2023 at 10 PM, the accused Suresh Singh and two others broke into Ramesh Kumar's home with iron rods, physically assaulted him causing serious injuries, and stole gold ornaments worth ₹50,000. Police have registered an FIR under Section 395 (dacoity — robbery by a group) and Section 323 (voluntarily causing hurt).
""",
    "EDUCATED": """
EXAMPLE:
INPUT: "The complainant Ramesh Kumar stated that on 15/08/2023 at 10 PM, the accused Suresh Singh along with 2 unknown persons came to his house armed with iron rods and assaulted him causing grievous injuries. The accused also took away gold ornaments worth Rs. 50,000. Case under Sections 395, 323 IPC registered."
OUTPUT: On 15 August 2023 at approximately 10:00 PM, complainant Ramesh Kumar reported that accused Suresh Singh and two unidentified individuals forcibly entered his residence armed with iron rods. They assaulted Ramesh Kumar causing grievous injuries, and misappropriated gold ornaments valued at ₹50,000. Charges registered: Section 395 IPC (dacoity — robbery by five or more persons, punishable with life imprisonment) and Section 323 IPC (voluntarily causing hurt — intentional physical injury, punishable up to 1 year).
""",
}


# ── Prompt builder ────────────────────────────────────────────

def build_prompt(fir_text, ipc_explanations_text, level):
    level_info = LITERACY_LEVELS[level]
    few_shot   = FEW_SHOT_EXAMPLES[level]

    prompt = f"""You are FIR-Simplify, an AI that helps Indian citizens understand their First Information Reports (FIRs).

TASK: Simplify the FIR text below so any citizen can understand it.

LITERACY LEVEL: {level_info['label']}
INSTRUCTIONS: {level_info['instruction']}

RULES:
- Do NOT add information not in the original FIR
- Keep all names, dates, and amounts exactly as written
- Output ONLY the simplified text — no headings, no bullet points
- Do not start with "This FIR states..." — write the content directly

IPC SECTION REFERENCE (use these, do not invent explanations):
{ipc_explanations_text if ipc_explanations_text else "No IPC sections identified."}

{few_shot}

NOW SIMPLIFY:
{fir_text[:1000]}

SIMPLIFIED ({level}):"""

    return prompt


# ── Gemini API caller ─────────────────────────────────────────

def call_gemini(prompt, api_key, model="gemini-flash-latest", retries=3):
    """Call Gemini API with retry logic for rate limits."""
    import google.generativeai as genai

    genai.configure(api_key=api_key)
    gemini_model = genai.GenerativeModel(model)

    for attempt in range(retries):
        try:
            response = gemini_model.generate_content(
                prompt,
                generation_config={
                    "temperature":       0.3,
                    "max_output_tokens": 600,
                    "top_p":             0.8,
                },
            )
            return response.text.strip()

        except Exception as e:
            err = str(e)
            if "429" in err or "quota" in err.lower():
                wait = 65 * (attempt + 1)
                log.warning(f"Rate limit. Waiting {wait}s (attempt {attempt+1})...")
                time.sleep(wait)
            elif "safety" in err.lower() or "400" in err:
                log.warning("Safety block — returning fallback text.")
                return "[This FIR content could not be processed. Please consult a legal aid center.]"
            else:
                log.warning(f"API error attempt {attempt+1}: {e}")
                time.sleep(5 * (attempt + 1))

    log.error("All retries exhausted.")
    return None


# ── Checkpoint helpers ────────────────────────────────────────

def load_checkpoint():
    if CHECKPOINT.exists():
        with open(CHECKPOINT) as f:
            d = json.load(f)
        log.info(f"Resuming: {len(d['done_ids'])} jobs already done")
        return set(d["done_ids"])
    return set()


def save_checkpoint(done_ids):
    with open(CHECKPOINT, "w") as f:
        json.dump({"done_ids": list(done_ids), "ts": datetime.now().isoformat()}, f)


def append_record(record):
    with open(OUTPUT_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ── Main runner ───────────────────────────────────────────────

def run_simplification(api_key, levels=None, delay=1.5):
    """
    Simplify all FIRs at all 3 literacy levels using Gemini API.
    Saves checkpoint every 10 FIRs — safe to re-run if interrupted.

    Args:
        api_key : Gemini API key
        levels  : list of levels, default ["VILLAGE","URBAN","EDUCATED"]
        delay   : seconds between API calls (free tier = 60 req/min)
    """
    if levels is None:
        levels = ["VILLAGE", "URBAN", "EDUCATED"]

    log.info("="*55)
    log.info("Phase 5 — FIR Simplification with Gemini API")
    log.info(f"Levels: {levels} | Delay: {delay}s")
    log.info("="*55)

    records = []
    with open(RAG_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    log.info(f"Loaded {len(records)} FIRs")

    done_ids    = load_checkpoint()
    total_calls = 0
    saved       = 0

    from tqdm import tqdm

    for r in tqdm(records, desc="Simplifying"):
        fir_id   = r["fir_id"]
        fir_text = r.get("clean_text", "")
        ipc_text = r.get("ipc_explanations_text", "")

        if not fir_text or len(fir_text.split()) < 20:
            continue

        # Skip if all levels already done for this FIR
        if all(f"{fir_id}_{lvl}" in done_ids for lvl in levels):
            continue

        simplified = {}

        for level in levels:
            job_id = f"{fir_id}_{level}"
            if job_id in done_ids:
                continue

            prompt = build_prompt(fir_text, ipc_text, level)
            result = call_gemini(prompt, api_key)
            total_calls += 1

            if result:
                simplified[level] = result
                done_ids.add(job_id)

            time.sleep(delay)

        if simplified:
            append_record({
                "fir_id":                fir_id,
                "ik_title":              r.get("ik_title", ""),
                "language":              r.get("language", ""),
                "crime_type":            r.get("crime_type", ""),
                "ipc_sections":          r.get("ipc_sections", []),
                "clean_text":            fir_text,
                "ipc_explanations_text": ipc_text,
                "simplified":            simplified,
                "processed_at":          datetime.now().isoformat(),
            })
            saved += 1

            if saved % 10 == 0:
                save_checkpoint(done_ids)
                log.info(f"Progress: {saved} FIRs | {total_calls} API calls")

    save_checkpoint(done_ids)
    log.info(f"\nComplete. {saved} FIRs simplified | {total_calls} total API calls")
    log.info(f"Output: {OUTPUT_FILE}")


# ── Single FIR helpers ────────────────────────────────────────

def simplify_one(fir_text, ipc_text, api_key, level="URBAN"):
    """Simplify a single FIR at one level. Use for testing / demo."""
    prompt = build_prompt(fir_text, ipc_text, level)
    return call_gemini(prompt, api_key)


def demo_all_levels(fir_text, ipc_text, api_key):
    """
    Show all 3 levels for one FIR.
    Use this for paper Table 3 (qualitative example).
    """
    print("="*60)
    print("ORIGINAL FIR TEXT:")
    print("-"*60)
    print(fir_text[:500])

    for level in ["VILLAGE", "URBAN", "EDUCATED"]:
        print(f"\n{'='*60}")
        print(f"  {LITERACY_LEVELS[level]['label'].upper()}")
        print("="*60)
        result = simplify_one(fir_text, ipc_text, api_key, level)
        print(result if result else "[API call failed]")
        time.sleep(2)


# ── Stats ─────────────────────────────────────────────────────

def print_stats():
    if not OUTPUT_FILE.exists():
        print("No output file yet.")
        return
    records = []
    with open(OUTPUT_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    print("\n" + "="*50)
    print("  Phase 5 — Simplification Statistics")
    print("="*50)
    print(f"  Total FIRs simplified : {len(records)}")
    for level in ["VILLAGE", "URBAN", "EDUCATED"]:
        count = sum(1 for r in records if level in r.get("simplified", {}))
        print(f"  {level:12} level   : {count}")
    print("="*50)


if __name__ == "__main__":
    import sys
    key = sys.argv[1] if len(sys.argv) > 1 else ""
    if not key:
        print("Usage: python simplifier.py YOUR_GEMINI_API_KEY")
    else:
        run_simplification(key)
