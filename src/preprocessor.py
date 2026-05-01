# ============================================================
# FIR-Simplify | Phase 2 — preprocessor.py
#
# Takes raw firs_raw.jsonl from Phase 1 and produces:
#   - firs_clean.jsonl  → deduplicated, normalized FIRs
#   - firs_stats.json   → dataset statistics for paper
#
# Steps:
#   1. Deduplicate by fir_id
#   2. Clean HTML artifacts and whitespace
#   3. Fix language detection (langdetect was wrong)
#   4. Fix IPC section extraction (filter false positives)
#   5. Expand crime type mapping
#   6. Add readability score
#   7. Flag code-mixed (Hinglish) FIRs
#   8. Save clean dataset
# ============================================================

import os
import re
import json
import logging
from pathlib import Path
from datetime import datetime
from collections import Counter

# ── Logging ──────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(
            "/content/drive/MyDrive/fir_simplify/logs/preprocessor.log"
        ),
    ],
)
log = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────
BASE       = Path("/content/drive/MyDrive/fir_simplify")
RAW_FILE   = BASE / "data/raw/firs_raw.jsonl"
CLEAN_FILE = BASE / "data/processed/firs_clean.jsonl"
STATS_FILE = BASE / "data/processed/firs_stats.json"

# ── Valid IPC sections whitelist ──────────────────────────────
# Only sections that actually exist in IPC/BNS.
# This filters out false positives like "Section 3 of Evidence Act"
VALID_IPC = {
    # Offences against body
    "299","300","302","303","304","304A","304B","305","306","307","308",
    "309","310","311","312","313","314","315","316","317","318","319",
    "320","321","322","323","324","325","326","326A","326B","327","328",
    "329","330","331","332","333","334","335","336","337","338","339",
    "340","341","342","343","344","345","346","347","348",
    # Sexual offences
    "354","354A","354B","354C","354D","375","376","376A","376B","376C",
    "376D","376E","377",
    # Kidnapping
    "359","360","361","362","363","363A","364","364A","365","366","366A",
    "366B","367","368","369",
    # Property offences
    "378","379","380","381","382","383","384","385","386","387","388",
    "389","390","391","392","393","394","395","396","397","398","399",
    "400","401","402","403","404","405","406","407","408","409","410",
    "411","412","413","414","415","416","417","418","419","420","421",
    "422","423","424","425","426","427","428","429","430","431","432",
    "433","434","435","436","437","438","439","440",
    # Documents / property marks
    "463","464","465","466","467","468","469","470","471","472","473",
    "474","475","476","477","477A",
    # Marriage offences
    "493","494","495","496","497","498","498A",
    # Defamation / insult
    "499","500","501","502","503","504","505","506","507","508","509",
    # Miscellaneous
    "34","109","120","120A","120B","121","121A","122","123","124","124A",
    "141","142","143","144","145","146","147","148","149","150","151",
    "152","153","153A","153B","160","161","162","163","164","165","166",
    "166A","166B","167","168","169","170","171","172","173","174","175",
    "176","177","178","179","180","181","182","183","184","185","186",
    "187","188","189","190","191","192","193","194","195","196","197",
    "198","199","200","201","202","203","204","205","206","207","208",
    "209","210","211","212","213","214","215","216","216A","217","218",
    "219","220","221","222","223","224","225","226","227","228","229",
    "230","231","232","233","234","235","236","237","238","239","240",
    "241","242","243","244","245","246","247","248","249","250","251",
    "252","253","254","255","256","257","258","259","260","261","262",
    "263","264","265","266","267","268","269","270","271","272","273",
    "274","275","276","277","278","279","280","281","282","283","284",
    "285","286","287","288","289","290","291","292","293","294","295",
    "295A","296","297","298",
}

# ── Expanded crime type map ───────────────────────────────────
CRIME_MAP = {
    # Murder / homicide
    "302": "murder", "303": "murder", "304": "culpable_homicide",
    "304A": "negligent_death", "304B": "dowry_death",
    "305": "abetment_suicide", "306": "abetment_suicide",
    "307": "attempt_murder", "308": "attempt_culpable_homicide",
    # Sexual offences
    "354": "assault_woman", "354A": "sexual_harassment",
    "354B": "assault_woman", "354C": "voyeurism",
    "354D": "stalking", "375": "rape", "376": "rape",
    "376A": "rape", "376B": "rape", "376C": "rape",
    "376D": "gang_rape", "376E": "repeat_rape", "377": "unnatural_offence",
    # Kidnapping
    "363": "kidnapping", "363A": "kidnapping", "364": "kidnapping",
    "364A": "kidnapping_ransom", "365": "kidnapping",
    "366": "kidnapping_woman", "366A": "kidnapping_minor",
    "367": "kidnapping", "368": "kidnapping",
    # Property offences
    "379": "theft", "380": "theft", "381": "theft",
    "382": "theft", "383": "extortion", "384": "extortion",
    "385": "extortion", "386": "extortion", "387": "extortion",
    "390": "robbery", "391": "dacoity", "392": "robbery",
    "393": "robbery", "394": "robbery", "395": "dacoity",
    "396": "dacoity_murder", "397": "robbery_hurt",
    "403": "dishonest_misappropriation", "405": "breach_of_trust",
    "406": "breach_of_trust", "407": "breach_of_trust",
    "408": "breach_of_trust", "409": "breach_of_trust",
    "415": "cheating", "416": "cheating", "417": "cheating",
    "418": "cheating", "419": "cheating", "420": "cheating",
    # Documents
    "465": "forgery", "467": "forgery", "468": "forgery",
    "469": "forgery_reputation", "471": "using_forged_document",
    # Marriage
    "494": "bigamy", "498A": "cruelty_husband",
    # Other
    "34": "common_intention", "120B": "criminal_conspiracy",
    "147": "rioting", "148": "rioting", "149": "unlawful_assembly",
    "153A": "promoting_enmity", "161": "bribery",
    "186": "obstruct_public_servant", "201": "destroy_evidence",
    "279": "rash_driving", "304A": "negligent_death",
    "323": "assault", "324": "assault", "325": "grievous_hurt",
    "326": "grievous_hurt", "327": "grievous_hurt",
    "499": "defamation", "500": "defamation",
    "503": "criminal_intimidation", "504": "intentional_insult",
    "506": "criminal_intimidation", "509": "outraging_modesty",
}

# Devanagari Unicode range — used to detect Hindi/Marathi script
DEVANAGARI_RE = re.compile(r'[\u0900-\u097F]')

# Common Hindi legal words found in FIRs
HINDI_LEGAL_WORDS = [
    'thana', 'mukadma', 'darj', 'accused', 'prathibadhi',
    'shikayat', 'suuchna', 'praathamiki', 'aavedan', 'nyayalaya',
    'adaalat', 'vaadi', 'prativaadi', 'gawah', 'saakshi',
]
HINDI_WORDS_RE = re.compile(
    '|'.join(HINDI_LEGAL_WORDS), re.IGNORECASE
)


# ── Step 1: Load raw data ─────────────────────────────────────

def load_raw(path):
    records = []
    with open(path, encoding='utf-8') as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                log.warning(f"Line {i} JSON error: {e}")
    log.info(f"Loaded {len(records)} raw records")
    return records


# ── Step 2: Deduplicate ───────────────────────────────────────

def deduplicate(records):
    seen = set()
    unique = []
    for r in records:
        fid = r.get('fir_id', '')
        if fid and fid not in seen:
            seen.add(fid)
            unique.append(r)
    removed = len(records) - len(unique)
    log.info(f"Deduplication: {len(records)} → {len(unique)} records ({removed} duplicates removed)")
    return unique


# ── Step 3: Clean text ────────────────────────────────────────

def clean_text(text):
    """Remove HTML artifacts, normalize whitespace, fix encoding."""
    if not text:
        return ""
    # Remove HTML tags if any slipped through
    text = re.sub(r'<[^>]+>', ' ', text)
    # Fix common HTML entities
    text = text.replace('&amp;', '&').replace('&lt;', '<') \
               .replace('&gt;', '>').replace('&nbsp;', ' ') \
               .replace('&#39;', "'").replace('&quot;', '"')
    # Remove excessive whitespace
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r' {2,}', ' ', text)
    # Remove page numbers (common in scraped judgements)
    text = re.sub(r'\bPage\s+\d+\s+of\s+\d+\b', '', text, flags=re.IGNORECASE)
    # Remove hearing dates headers
    text = re.sub(r'\d{1,2}/\d{1,2}/\d{4}\s*$', '', text, flags=re.MULTILINE)
    return text.strip()


# ── Step 4: Fix language detection ───────────────────────────

def detect_language(text):
    """
    Better language detection than plain langdetect.
    Checks for Devanagari script and Hindi legal keywords
    before falling back to langdetect.
    """
    # If text contains Devanagari characters → Hindi or Marathi
    devanagari_count = len(DEVANAGARI_RE.findall(text))
    if devanagari_count > 10:
        # More than 10 Devanagari chars = clearly Hindi/Marathi script
        return "hi"

    # Check for Hindi legal words in Roman script (code-mixed)
    hindi_word_hits = len(HINDI_WORDS_RE.findall(text[:1000]))
    if hindi_word_hits >= 2:
        return "hi-roman"   # Hinglish — Hindi in Roman script

    # Fall back to langdetect for other languages
    try:
        from langdetect import detect
        lang = detect(text[:500])
        # langdetect sometimes says 'en' for Indian legal English
        # If text has Indian legal markers, keep as 'en-IN'
        indian_markers = ['thana', 'crpc', 'ipc', 'fir', 'complainant']
        hits = sum(1 for m in indian_markers if m.lower() in text.lower())
        if lang == 'en' and hits >= 2:
            return "en-IN"
        return lang
    except Exception:
        return "en-IN"   # default for Indian legal text


def is_code_mixed(text):
    """
    Returns True if FIR contains both English legal terms
    and Hindi/regional words — i.e. is code-mixed (Hinglish).
    """
    has_english = bool(re.search(r'\b(the|accused|complainant|police|FIR)\b', text, re.I))
    has_hindi   = bool(HINDI_WORDS_RE.search(text)) or len(DEVANAGARI_RE.findall(text)) > 5
    return has_english and has_hindi


# ── Step 5: Fix IPC extraction ────────────────────────────────

def extract_clean_ipc(text):
    """
    Extract IPC sections from text and filter using whitelist.
    Only returns sections that actually exist in IPC/BNS.
    """
    raw_pattern = re.compile(
        r'\b(?:Section|Sec\.?|IPC|BNS|u/s|under\s+section)\s*'
        r'(\d{1,3}[A-Z]?(?:\s*/\s*\d{1,3}[A-Z]?)*)',
        re.IGNORECASE
    )
    matches = raw_pattern.findall(text)
    sections = []
    for m in matches:
        # Handle compound sections like "302/34"
        parts = re.split(r'/', m)
        for part in parts:
            sec = re.sub(r'\s+', '', part).strip().upper()
            # Remove leading zeros
            sec = re.sub(r'^0+', '', sec)
            if sec in VALID_IPC:
                sections.append(sec)
    return sorted(set(sections))


def infer_crime(sections):
    for s in sections:
        if s in CRIME_MAP:
            return CRIME_MAP[s]
    return "other"


# ── Step 6: Readability score ─────────────────────────────────

def readability_score(text):
    """
    Simple readability estimate — avg sentence length.
    Lower = simpler. This goes into paper's Table 1.
    Professional legal text: typically 25-40 words/sentence.
    Target simplified output: 10-15 words/sentence.
    """
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
    if not sentences:
        return 0.0
    avg_words = sum(len(s.split()) for s in sentences) / len(sentences)
    return round(avg_words, 1)


# ── Step 7: Process a single record ──────────────────────────

def process_record(r):
    """Apply all cleaning steps to one FIR record."""
    raw_text     = r.get('raw_text', '')
    clean        = clean_text(raw_text)
    ipc_sections = extract_clean_ipc(clean)
    language     = detect_language(clean)
    crime        = infer_crime(ipc_sections)
    code_mixed   = is_code_mixed(clean)
    readability  = readability_score(clean)

    return {
        "fir_id":        r['fir_id'],
        "source":        r.get('source', 'indian_kanoon_api'),
        "ik_tid":        r.get('ik_tid', ''),
        "ik_title":      r.get('ik_title', ''),
        "raw_text":      raw_text,          # keep original
        "clean_text":    clean,             # cleaned version
        "language":      language,
        "is_code_mixed": code_mixed,
        "ipc_sections":  ipc_sections,
        "crime_type":    crime,
        "char_length":   len(clean),
        "word_count":    len(clean.split()),
        "readability_avg_words_per_sentence": readability,
        "processed_at":  datetime.now().isoformat(),
    }


# ── Step 8: Save clean dataset ────────────────────────────────

def save_clean(records, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    log.info(f"Saved {len(records)} clean records → {path}")


# ── Stats for paper ───────────────────────────────────────────

def compute_stats(records):
    langs      = Counter(r['language']   for r in records)
    crimes     = Counter(r['crime_type'] for r in records)
    code_mixed = sum(1 for r in records if r['is_code_mixed'])
    all_ipc    = []
    for r in records:
        all_ipc.extend(r['ipc_sections'])
    top_ipc    = Counter(all_ipc).most_common(15)
    avg_len    = sum(r['char_length'] for r in records) / max(len(records), 1)
    avg_words  = sum(r['word_count']  for r in records) / max(len(records), 1)
    avg_read   = sum(r['readability_avg_words_per_sentence'] for r in records) / max(len(records), 1)

    stats = {
        "total_firs":        len(records),
        "avg_char_length":   round(avg_len, 1),
        "avg_word_count":    round(avg_words, 1),
        "avg_readability":   round(avg_read, 1),
        "code_mixed_count":  code_mixed,
        "code_mixed_pct":    round(code_mixed / max(len(records), 1) * 100, 1),
        "language_dist":     dict(langs.most_common()),
        "crime_dist":        dict(crimes.most_common()),
        "top_ipc_sections":  dict(top_ipc),
        "generated_at":      datetime.now().isoformat(),
    }
    return stats


def print_stats(stats):
    print("\n" + "="*55)
    print("  FIR-Corpus-India — Phase 2 Dataset Statistics")
    print("="*55)
    print(f"  Total FIRs         : {stats['total_firs']}")
    print(f"  Avg word count     : {stats['avg_word_count']}")
    print(f"  Avg char length    : {stats['avg_char_length']}")
    print(f"  Avg sentence length: {stats['avg_readability']} words/sentence")
    print(f"  Code-mixed FIRs    : {stats['code_mixed_count']} ({stats['code_mixed_pct']}%)")
    print(f"\n  Language distribution:")
    for lang, count in stats['language_dist'].items():
        bar = "█" * int(count / max(stats['language_dist'].values()) * 25)
        print(f"    {lang:12} {bar} {count}")
    print(f"\n  Crime type distribution:")
    for crime, count in list(stats['crime_dist'].items())[:10]:
        print(f"    {crime:30} {count}")
    print(f"\n  Top IPC sections (after filtering):")
    for sec, count in list(stats['top_ipc_sections'].items())[:10]:
        print(f"    IPC {sec:8} : {count} times")
    print("="*55 + "\n")


# ── Main ──────────────────────────────────────────────────────

def run_preprocessing():
    log.info("="*55)
    log.info("FIR-Simplify | Phase 2 — Preprocessing Starting")
    log.info("="*55)

    # Load
    raw_records = load_raw(RAW_FILE)

    # Deduplicate
    records = deduplicate(raw_records)

    # Process each record
    log.info("Processing records...")
    clean_records = []
    skipped = 0
    for r in records:
        try:
            cleaned = process_record(r)
            # Skip if text too short after cleaning
            if cleaned['word_count'] < 30:
                skipped += 1
                continue
            clean_records.append(cleaned)
        except Exception as e:
            log.warning(f"Error processing {r.get('fir_id', '?')}: {e}")
            skipped += 1

    log.info(f"Processing done: {len(clean_records)} kept, {skipped} skipped (too short)")

    # Save
    save_clean(clean_records, CLEAN_FILE)

    # Stats
    stats = compute_stats(clean_records)
    with open(STATS_FILE, 'w') as f:
        json.dump(stats, f, indent=2)
    log.info(f"Stats saved → {STATS_FILE}")

    print_stats(stats)
    return clean_records


if __name__ == "__main__":
    run_preprocessing()
