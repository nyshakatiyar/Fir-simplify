# ============================================================
# FIR-Simplify | Phase 1 — scraper_v2.py
# Uses the OFFICIAL Indian Kanoon API (api.indiankanoon.org)
# No 403 errors. No scraping blocks. Legal and reliable.
#
# SETUP (do this ONCE before running):
# 1. Go to https://api.indiankanoon.org
# 2. Create a free account
# 3. Go to your profile → generate API token
# 4. Paste token in IK_API_TOKEN below
# ============================================================

import os
import re
import json
import time
import logging
import hashlib
from pathlib import Path
from datetime import datetime

import requests
from tqdm import tqdm

# ── Logging ──────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("/content/drive/MyDrive/fir_simplify/logs/scraper_v2.log"),
    ],
)
log = logging.getLogger(__name__)

# ── CONFIG — PASTE YOUR TOKEN HERE ───────────────────────────
IK_API_TOKEN = "ae53be15d129ba0016fa232f662cf99c5410aa8b"   # ← replace this

API_BASE     = "https://api.indiankanoon.org"
RAW_DIR      = Path("/content/drive/MyDrive/fir_simplify/data/raw")
OUTPUT_FILE  = RAW_DIR / "firs_raw.jsonl"
CHECKPOINT   = RAW_DIR / "checkpoint.json"
REQUEST_DELAY = 1.0   # seconds between API calls (be polite)

# ── Search queries — balanced across crime types & languages ─
SEARCH_QUERIES = [
    # English crime-specific
    "FIR First Information Report murder IPC 302",
    "FIR First Information Report rape IPC 376",
    "FIR First Information Report dowry death IPC 304B",
    "FIR First Information Report kidnapping abduction IPC 363",
    "FIR First Information Report theft robbery IPC 379",
    "FIR First Information Report cheating fraud IPC 420",
    "FIR First Information Report assault hurt IPC 323",
    "FIR First Information Report criminal intimidation IPC 506",
    "FIR First Information Report cruelty wife IPC 498A",
    "FIR First Information Report dacoity IPC 395",
    # Hindi / regional
    "prathamiki soochna prativedana murder",
    "FIR darj murder thana",
    "FIR complainant accused police station Tamil Nadu",
    "FIR complainant accused police station Maharashtra",
    "FIR complainant accused police station Karnataka",
    "FIR complainant accused police station Rajasthan",
    "FIR complainant accused police station UP",
    "case registered FIR contents BNS",
    "FIR lodged police station informant stated",
    "case FIR text victim accused IPC section",
]

# ── IPC/BNS section extractor ─────────────────────────────────
IPC_RE = re.compile(
    r'\b(?:Section|Sec\.?|IPC|BNS|u/s|under\s+section)\s*'
    r'(\d{1,3}[A-Z]?(?:\s*/\s*\d{1,3}[A-Z]?)*)',
    re.IGNORECASE
)

# Phrases that signal a paragraph is describing FIR content
FIR_SIGNALS = re.compile(
    r'first\s+information\s+report'
    r'|\bFIR\b'
    r'|FIR\s+No\.'
    r'|registered\s+at.{0,30}police\s+station'
    r'|complainant\s+stated'
    r'|informant\s+stated'
    r'|case\s+registered\s+under'
    r'|crime\s+number'
    r'|F\.I\.R\.'
    r'|prathamiki\s+soochna'
    r'|muqadma\s+darj'
    r'|FIR\s+darj',
    re.IGNORECASE
)

CRIME_MAP = {
    "302": "murder", "304": "culpable_homicide", "304B": "dowry_death",
    "306": "abetment_suicide", "307": "attempt_murder", "323": "assault",
    "354": "assault_woman", "363": "kidnapping", "376": "rape",
    "379": "theft", "380": "theft_dwelling", "392": "robbery",
    "395": "dacoity", "406": "breach_of_trust", "420": "cheating",
    "498A": "cruelty_husband", "504": "intentional_insult",
    "506": "criminal_intimidation",
}

# ── API helpers ───────────────────────────────────────────────

def api_headers():
    return {
        "Authorization": f"Token {IK_API_TOKEN}",
        "Accept": "application/json",
    }


def api_search(query, pagenum=0):
    """
    Search Indian Kanoon API.
    Returns list of doc dicts: [{tid, title, headline, ...}, ...]
    """
    url = f"{API_BASE}/search/"
    params = {"formInput": query, "pagenum": pagenum}
    try:
        resp = requests.post(url, data=params, headers=api_headers(), timeout=15)
        if resp.status_code == 200:
            data = resp.json()
            return data.get("docs", [])
        else:
            log.warning(f"Search API returned {resp.status_code} for query: {query[:40]}")
            return []
    except Exception as e:
        log.error(f"Search API error: {e}")
        return []


def api_fetch_doc(tid):
    """
    Fetch full text of a document by its tid (Indian Kanoon doc ID).
    Returns text string or None.
    """
    url = f"{API_BASE}/doc/{tid}/"
    try:
        resp = requests.post(url, headers=api_headers(), timeout=20)
        if resp.status_code == 200:
            data = resp.json()
            # API returns doc text in 'doc' field as HTML
            # Strip HTML tags to get plain text
            html = data.get("doc", "")
            text = re.sub(r'<[^>]+>', ' ', html)
            text = re.sub(r'\s+', ' ', text).strip()
            return text if len(text) > 200 else None
        else:
            log.warning(f"Doc API returned {resp.status_code} for tid: {tid}")
            return None
    except Exception as e:
        log.error(f"Doc API error for tid {tid}: {e}")
        return None


# ── FIR extraction ────────────────────────────────────────────

def extract_fir_paragraphs(text):
    """
    Split judgement into paragraphs, keep only FIR-relevant ones.
    Returns joined string or None if no FIR content found.
    """
    paragraphs = [p.strip() for p in text.split('.') if len(p.strip()) > 60]
    fir_paras  = [p for p in paragraphs if FIR_SIGNALS.search(p)]
    if not fir_paras:
        return None
    # Keep best 5 paragraphs to avoid pulling entire judgement
    return '. '.join(fir_paras[:5]).strip()


def extract_ipc_sections(text):
    matches = IPC_RE.findall(text)
    return sorted(set(re.sub(r'\s+', '', m).strip() for m in matches if m.strip()))


def infer_crime(sections):
    for s in sections:
        c = s.replace(" ", "").upper()
        if c in CRIME_MAP:
            return CRIME_MAP[c]
    return "other"


def make_id(text, tid):
    h = hashlib.md5((text[:200] + str(tid)).encode()).hexdigest()[:10].upper()
    return f"IK_{h}"


# ── Checkpoint helpers ────────────────────────────────────────

def load_checkpoint():
    if CHECKPOINT.exists():
        with open(CHECKPOINT) as f:
            d = json.load(f)
        log.info(f"Resuming from checkpoint: {len(d['ids'])} FIRs already saved")
        return set(d["ids"])
    return set()


def save_checkpoint(ids):
    with open(CHECKPOINT, "w") as f:
        json.dump({"ids": list(ids), "ts": datetime.now().isoformat()}, f)


def append_record(record):
    with open(OUTPUT_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ── Main runner ───────────────────────────────────────────────

def run_scraper(target=600, pages_per_query=6):
    """
    Main collection loop using the Indian Kanoon official API.
    Saves progress every 10 FIRs to survive Colab disconnections.
    """
    if IK_API_TOKEN == "YOUR_TOKEN_HERE":
        print("\n" + "="*60)
        print("  ERROR: You haven't set your API token!")
        print("  1. Go to: https://api.indiankanoon.org")
        print("  2. Create account → Profile → Generate token")
        print("  3. Replace YOUR_TOKEN_HERE in this file")
        print("="*60 + "\n")
        return

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    log.info("="*60)
    log.info("FIR-Simplify Phase 1 — Starting data collection")
    log.info(f"Target: {target} FIRs | API: {API_BASE}")
    log.info("="*60)

    saved_ids = load_checkpoint()
    total     = len(saved_ids)

    for query in SEARCH_QUERIES:
        if total >= target:
            break

        log.info(f"\nQuery: '{query[:50]}'")

        for page in range(pages_per_query):
            if total >= target:
                break

            docs = api_search(query, pagenum=page)
            if not docs:
                log.info(f"  No results on page {page}, next query.")
                break

            log.info(f"  Page {page}: {len(docs)} documents found")

            for doc in tqdm(docs, desc=f"  Processing page {page}", leave=False):
                if total >= target:
                    break

                tid = doc.get("tid")
                if not tid:
                    continue

                time.sleep(REQUEST_DELAY)

                full_text = api_fetch_doc(tid)
                if not full_text:
                    continue

                fir_text = extract_fir_paragraphs(full_text)
                if not fir_text:
                    continue

                fir_id = make_id(fir_text, tid)
                if fir_id in saved_ids:
                    continue

                ipc  = extract_ipc_sections(fir_text)
                lang = _detect_lang(fir_text)

                record = {
                    "fir_id":       fir_id,
                    "source":       "indian_kanoon_api",
                    "ik_tid":       tid,
                    "ik_title":     doc.get("title", ""),
                    "raw_text":     fir_text,
                    "language":     lang,
                    "script":       "devanagari" if lang in ("hi","mr","ne") else "other",
                    "ipc_sections": ipc,
                    "crime_type":   infer_crime(ipc),
                    "char_length":  len(fir_text),
                    "scraped_at":   datetime.now().isoformat(),
                }

                append_record(record)
                saved_ids.add(fir_id)
                total += 1

                if total % 10 == 0:
                    save_checkpoint(saved_ids)
                    log.info(f"  Progress: {total}/{target} FIRs saved")

            time.sleep(REQUEST_DELAY)

    save_checkpoint(saved_ids)
    log.info(f"\nDone. Total FIRs collected: {total}")
    log.info(f"Output: {OUTPUT_FILE}")


def _detect_lang(text):
    try:
        from langdetect import detect
        return detect(text[:500])
    except Exception:
        return "unknown"


# ── Stats printer ─────────────────────────────────────────────

def print_stats():
    if not OUTPUT_FILE.exists():
        print("No data yet. Run scraper first.")
        return

    records = []
    with open(OUTPUT_FILE, encoding="utf-8") as f:
        for line in f:
            try:
                records.append(json.loads(line.strip()))
            except Exception:
                continue

    from collections import Counter
    langs  = Counter(r["language"]   for r in records)
    crimes = Counter(r["crime_type"] for r in records)
    all_ipc = []
    for r in records:
        all_ipc.extend(r["ipc_sections"])
    top_ipc = Counter(all_ipc).most_common(10)
    avg_len = sum(r["char_length"] for r in records) / max(len(records), 1)

    print("\n" + "="*52)
    print("  FIR-Corpus-India — Dataset Statistics")
    print("="*52)
    print(f"  Total FIRs   : {len(records)}")
    print(f"  Avg length   : {avg_len:.0f} chars")
    print(f"\n  Languages:")
    for l, c in langs.most_common():
        bar = "█" * int(c / max(langs.values()) * 20)
        print(f"    {l:8}  {bar} {c}")
    print(f"\n  Crime types:")
    for cr, c in crimes.most_common(8):
        print(f"    {cr:25} {c}")
    print(f"\n  Top IPC sections:")
    for s, c in top_ipc:
        print(f"    IPC {s:8} : {c} times")
    print("="*52 + "\n")


if __name__ == "__main__":
    run_scraper(target=600, pages_per_query=6)
    print_stats()
