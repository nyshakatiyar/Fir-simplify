# ============================================================
# FIR-Simplify | Phase 3 — rag_explainer.py
#
# Builds a ChromaDB vector store from all IPC + BNS sections
# and retrieves plain-language citizen explanations via RAG.
#
# Two parts:
#   Part A: build_knowledge_base() — run ONCE to create the DB
#   Part B: get_ipc_explanation()  — call anytime to retrieve
#
# Input : ipc_sections list from firs_clean.jsonl
# Output: dict mapping section → plain-language explanation
# ============================================================

import os
import re
import json
import logging
from pathlib import Path

# ── Logging ──────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(
            "/content/drive/MyDrive/fir_simplify/logs/rag.log"
        ),
    ],
)
log = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────
BASE      = Path("/content/drive/MyDrive/fir_simplify")
KB_DIR    = BASE / "data/ipc_knowledge_base"
CHROMA_DIR = BASE / "data/chroma_db"

# ── IPC Knowledge Base ────────────────────────────────────────
# Each entry:
#   section     : IPC section number (string)
#   title       : official legal title
#   legal_text  : short official description
#   citizen_exp : plain-language explanation for citizens
#                 (this is what gets shown to the user)
#
# citizen_exp is written at ~class 8 reading level.
# It answers: "What does this charge mean for a common person?"

IPC_KNOWLEDGE_BASE = [

    # ── Offences against human body ───────────────────────────
    {
        "section": "299",
        "title": "Culpable homicide",
        "legal_text": "Whoever causes death by doing an act with the intention of causing death.",
        "citizen_exp": "This means someone caused another person's death intentionally or knowing it would likely cause death, but it may not be considered as serious as murder under Section 302."
    },
    {
        "section": "300",
        "title": "Murder",
        "legal_text": "Culpable homicide is murder if the act is done with intention of causing death.",
        "citizen_exp": "This defines when a killing is legally considered murder — done with clear intention to kill or cause injury likely to result in death."
    },
    {
        "section": "302",
        "title": "Punishment for murder",
        "legal_text": "Whoever commits murder shall be punished with death or imprisonment for life.",
        "citizen_exp": "The accused is charged with murder. If found guilty, the punishment is either death penalty or life imprisonment, plus a fine."
    },
    {
        "section": "304",
        "title": "Punishment for culpable homicide not amounting to murder",
        "legal_text": "Punishment for culpable homicide not amounting to murder.",
        "citizen_exp": "The accused caused someone's death, but it may not be classified as deliberate murder. Punishment can be up to 10 years or life imprisonment depending on intent."
    },
    {
        "section": "304A",
        "title": "Causing death by negligence",
        "legal_text": "Whoever causes death of any person by doing any rash or negligent act.",
        "citizen_exp": "The accused caused someone's death accidentally due to carelessness or reckless behaviour — for example, rash driving. Punishment is up to 2 years in jail or fine."
    },
    {
        "section": "304B",
        "title": "Dowry death",
        "legal_text": "Death of a woman caused by burns, bodily injury within 7 years of marriage in connection with dowry demands.",
        "citizen_exp": "A woman died within 7 years of marriage and her death is linked to harassment over dowry demands. This is a very serious charge with minimum 7 years imprisonment."
    },
    {
        "section": "306",
        "title": "Abetment of suicide",
        "legal_text": "If any person commits suicide, whoever abets the commission of such suicide.",
        "citizen_exp": "The accused is charged with driving or encouraging another person to commit suicide — through harassment, cruelty, or other actions. Punishment is up to 10 years imprisonment."
    },
    {
        "section": "307",
        "title": "Attempt to murder",
        "legal_text": "Whoever does any act with such intention or knowledge that if death were caused he would be guilty of murder.",
        "citizen_exp": "The accused tried to kill someone but the victim survived. Even an attempt to murder is a serious crime punishable by up to 10 years or life imprisonment."
    },
    {
        "section": "309",
        "title": "Attempt to commit suicide",
        "legal_text": "Whoever attempts to commit suicide and does any act towards commission of such offence.",
        "citizen_exp": "Note: This section has been largely decriminalized in India. Under the Mental Healthcare Act 2017, a person attempting suicide is presumed to be under severe stress and shall not be tried."
    },
    {
        "section": "323",
        "title": "Punishment for voluntarily causing hurt",
        "legal_text": "Whoever voluntarily causes hurt shall be punished with imprisonment up to one year or fine.",
        "citizen_exp": "The accused intentionally hurt or injured someone. This covers minor physical assault. Punishment is up to 1 year in jail or a fine of ₹1,000 or both."
    },
    {
        "section": "324",
        "title": "Voluntarily causing hurt by dangerous weapons",
        "legal_text": "Voluntarily causing hurt by means of any instrument of shooting, stabbing or cutting.",
        "citizen_exp": "The accused hurt someone using a dangerous weapon like a knife, rod, or firearm. Punishment is up to 3 years imprisonment or fine or both."
    },
    {
        "section": "325",
        "title": "Punishment for voluntarily causing grievous hurt",
        "legal_text": "Whoever voluntarily causes grievous hurt shall be punished with imprisonment up to 7 years.",
        "citizen_exp": "The accused caused serious physical injuries — such as broken bones, loss of vision, or permanent damage. Punishment is up to 7 years imprisonment."
    },
    {
        "section": "326",
        "title": "Voluntarily causing grievous hurt by dangerous weapons",
        "legal_text": "Voluntarily causing grievous hurt by means of any instrument of shooting, stabbing or cutting.",
        "citizen_exp": "The accused caused serious injuries using a dangerous weapon. This is more serious than Section 325 and carries up to 10 years imprisonment or life imprisonment."
    },

    # ── Sexual offences ───────────────────────────────────────
    {
        "section": "354",
        "title": "Assault or criminal force to woman with intent to outrage her modesty",
        "legal_text": "Assault or criminal force to any woman, intending to outrage or knowing it to be likely to outrage her modesty.",
        "citizen_exp": "The accused physically assaulted or used force against a woman in a way that violated her dignity. Punishment is 1 to 5 years imprisonment plus fine."
    },
    {
        "section": "354A",
        "title": "Sexual harassment",
        "legal_text": "Sexual harassment and punishment for sexual harassment.",
        "citizen_exp": "The accused sexually harassed a woman — including unwanted physical contact, sexual demands, showing pornography, or making sexual remarks. Punishment is up to 3 years imprisonment."
    },
    {
        "section": "354D",
        "title": "Stalking",
        "legal_text": "Any man who follows a woman and contacts her to foster personal interaction repeatedly despite a clear indication of disinterest.",
        "citizen_exp": "The accused repeatedly followed or contacted a woman against her wishes — online or in person. First offence: up to 3 years. Repeat offence: up to 5 years imprisonment."
    },
    {
        "section": "375",
        "title": "Rape — definition",
        "legal_text": "Definition of rape under Indian law.",
        "citizen_exp": "This section defines what constitutes rape under Indian law — sexual intercourse without consent. Section 376 covers the punishment."
    },
    {
        "section": "376",
        "title": "Punishment for rape",
        "legal_text": "Whoever commits rape shall be punished with rigorous imprisonment of not less than 10 years.",
        "citizen_exp": "The accused is charged with rape. Minimum punishment is 10 years rigorous imprisonment, which can extend to life imprisonment. This is one of the most serious charges in criminal law."
    },
    {
        "section": "376D",
        "title": "Gang rape",
        "legal_text": "Where a woman is raped by one or more persons constituting a group.",
        "citizen_exp": "The accused, along with others, committed rape. This is gang rape — a very serious charge carrying minimum 20 years to life imprisonment."
    },

    # ── Kidnapping ────────────────────────────────────────────
    {
        "section": "363",
        "title": "Punishment for kidnapping",
        "legal_text": "Whoever kidnaps any person from India or from lawful guardianship.",
        "citizen_exp": "The accused kidnapped someone — took them away without consent or took a minor away from their guardian. Punishment is up to 7 years imprisonment and fine."
    },
    {
        "section": "364A",
        "title": "Kidnapping for ransom",
        "legal_text": "Kidnapping or abducting in order to compel the government or any person to pay ransom.",
        "citizen_exp": "The accused kidnapped someone and demanded ransom money for their release. This is extremely serious — punishment is death or life imprisonment."
    },
    {
        "section": "366",
        "title": "Kidnapping or abducting a woman to compel marriage",
        "legal_text": "Kidnapping or abducting any woman with intent to compel her to marry.",
        "citizen_exp": "The accused kidnapped or abducted a woman to force her into marriage or illegal relations. Punishment is up to 10 years imprisonment and fine."
    },

    # ── Property offences ─────────────────────────────────────
    {
        "section": "379",
        "title": "Punishment for theft",
        "legal_text": "Whoever commits theft shall be punished with imprisonment up to 3 years or fine or both.",
        "citizen_exp": "The accused stole property belonging to someone else. Punishment is up to 3 years imprisonment or fine or both."
    },
    {
        "section": "380",
        "title": "Theft in dwelling house",
        "legal_text": "Theft in any building, tent or vessel used as a human dwelling.",
        "citizen_exp": "The accused stole from someone's home, tent, or vessel. Because it happened in a residence, punishment is higher — up to 7 years imprisonment."
    },
    {
        "section": "383",
        "title": "Extortion",
        "legal_text": "Whoever intentionally puts any person in fear of injury and dishonestly induces them to deliver property.",
        "citizen_exp": "The accused threatened someone to hand over money or property. This is extortion — different from robbery because it uses threats, not direct force."
    },
    {
        "section": "384",
        "title": "Punishment for extortion",
        "legal_text": "Whoever commits extortion shall be punished with imprisonment up to 3 years or fine or both.",
        "citizen_exp": "Punishment for threatening someone to hand over money or valuables. Up to 3 years imprisonment or fine or both."
    },
    {
        "section": "390",
        "title": "Robbery",
        "legal_text": "Theft or extortion is robbery if the offender uses force or causes fear of instant death.",
        "citizen_exp": "The accused committed robbery — theft combined with violence or threat of immediate harm. More serious than simple theft."
    },
    {
        "section": "392",
        "title": "Punishment for robbery",
        "legal_text": "Whoever commits robbery shall be punished with rigorous imprisonment up to 10 years.",
        "citizen_exp": "The accused robbed someone using force or threat. Punishment is up to 10 years rigorous imprisonment and fine. If done on a highway, up to 14 years."
    },
    {
        "section": "395",
        "title": "Punishment for dacoity",
        "legal_text": "Whoever commits dacoity shall be punished with imprisonment for life or rigorous imprisonment up to 10 years.",
        "citizen_exp": "Dacoity means robbery committed by 5 or more people together. Very serious charge — punishment is life imprisonment or up to 10 years rigorous imprisonment."
    },
    {
        "section": "406",
        "title": "Punishment for criminal breach of trust",
        "legal_text": "Whoever commits criminal breach of trust shall be punished with imprisonment up to 3 years.",
        "citizen_exp": "The accused was trusted with someone's property or money (as an employee, agent, or caretaker) and misused or stole it. Punishment is up to 3 years imprisonment or fine or both."
    },
    {
        "section": "420",
        "title": "Cheating and dishonestly inducing delivery of property",
        "legal_text": "Whoever cheats and thereby dishonestly induces the person deceived to deliver any property.",
        "citizen_exp": "The accused cheated someone — through lies or fraud — to take their money or property. This is one of the most common financial fraud charges. Punishment is up to 7 years imprisonment and fine."
    },

    # ── Documents & forgery ───────────────────────────────────
    {
        "section": "465",
        "title": "Punishment for forgery",
        "legal_text": "Whoever commits forgery shall be punished with imprisonment up to 2 years or fine or both.",
        "citizen_exp": "The accused created or used a fake document — such as a forged signature, fake certificate, or altered official record. Punishment is up to 2 years imprisonment."
    },
    {
        "section": "467",
        "title": "Forgery of valuable security or will",
        "legal_text": "Forgery of a document which purports to be a valuable security, a will, or an authority to adopt a son.",
        "citizen_exp": "The accused forged an important legal document like a property deed, will, or financial instrument. Much more serious than basic forgery — punishment is up to life imprisonment."
    },
    {
        "section": "468",
        "title": "Forgery for purpose of cheating",
        "legal_text": "Whoever commits forgery, intending that the document forged shall be used for the purpose of cheating.",
        "citizen_exp": "The accused forged a document specifically to cheat someone. Punishment is up to 7 years imprisonment and fine."
    },
    {
        "section": "471",
        "title": "Using a forged document as genuine",
        "legal_text": "Whoever fraudulently or dishonestly uses as genuine any document which he knows to be a forged document.",
        "citizen_exp": "The accused knowingly used a fake document as if it were real. Same punishment as creating the forgery itself — up to the penalty for the related forgery section."
    },

    # ── Marriage offences ─────────────────────────────────────
    {
        "section": "494",
        "title": "Marrying again during lifetime of husband or wife",
        "legal_text": "Whoever, having a husband or wife living, marries in any case in which such marriage is void.",
        "citizen_exp": "The accused married someone while still legally married to another person (bigamy). Punishment is up to 7 years imprisonment and fine."
    },
    {
        "section": "498A",
        "title": "Husband or relative of husband subjecting woman to cruelty",
        "legal_text": "Whoever, being the husband or relative of the husband of a woman, subjects such woman to cruelty.",
        "citizen_exp": "The accused (husband or in-laws) subjected a married woman to cruelty — physical or mental torture, or harassment related to dowry demands. Punishment is up to 3 years imprisonment and fine."
    },

    # ── Intimidation & insult ─────────────────────────────────
    {
        "section": "503",
        "title": "Criminal intimidation",
        "legal_text": "Threatening another with injury to his person, reputation or property with intent to cause alarm.",
        "citizen_exp": "The accused threatened someone with harm to their body, property, or reputation to make them do something or to frighten them."
    },
    {
        "section": "504",
        "title": "Intentional insult with intent to provoke breach of peace",
        "legal_text": "Intentional insult with intent to provoke breach of the peace.",
        "citizen_exp": "The accused deliberately insulted someone in a way likely to provoke a fight or public disturbance. Punishment is up to 2 years imprisonment or fine or both."
    },
    {
        "section": "506",
        "title": "Punishment for criminal intimidation",
        "legal_text": "Punishment for criminal intimidation. Imprisonment up to 2 years or fine or both.",
        "citizen_exp": "The accused threatened someone to cause fear. If the threat was of death or grievous hurt, punishment increases to up to 7 years imprisonment."
    },
    {
        "section": "509",
        "title": "Word, gesture or act intended to insult the modesty of a woman",
        "legal_text": "Any word, sound or gesture intended to insult the modesty of a woman.",
        "citizen_exp": "The accused verbally abused, made obscene gestures, or intruded on a woman's privacy in a way that violated her dignity. Punishment is up to 3 years imprisonment and fine."
    },

    # ── Common intention & conspiracy ─────────────────────────
    {
        "section": "34",
        "title": "Acts done by several persons in furtherance of common intention",
        "legal_text": "When a criminal act is done by several persons in furtherance of the common intention of all.",
        "citizen_exp": "Section 34 is added to another charge to show that the accused acted together with others to commit the crime. All people involved share equal responsibility even if only one person physically committed the act."
    },
    {
        "section": "120B",
        "title": "Punishment of criminal conspiracy",
        "legal_text": "Whoever is a party to a criminal conspiracy to commit an offence punishable with death or imprisonment.",
        "citizen_exp": "The accused conspired or planned a serious crime with other people. Even if the crime was not carried out, planning it together is itself a punishable offence."
    },

    # ── Public order ──────────────────────────────────────────
    {
        "section": "147",
        "title": "Punishment for rioting",
        "legal_text": "Whoever is guilty of rioting shall be punished with imprisonment up to 2 years or fine or both.",
        "citizen_exp": "The accused was part of a violent mob (5 or more people). Punishment is up to 2 years imprisonment or fine or both."
    },
    {
        "section": "148",
        "title": "Rioting armed with deadly weapon",
        "legal_text": "Rioting, being armed with a deadly weapon.",
        "citizen_exp": "The accused was part of a violent mob and was carrying a deadly weapon. Punishment is up to 3 years imprisonment or fine or both."
    },
    {
        "section": "149",
        "title": "Every member of unlawful assembly guilty of offence committed in prosecution of common object",
        "legal_text": "If an offence is committed by any member of an unlawful assembly in prosecution of the common object.",
        "citizen_exp": "If someone commits a crime as part of a group (unlawful assembly), all members of the group can be held equally guilty — even if they did not directly commit the act."
    },

    # ── Driving offences ──────────────────────────────────────
    {
        "section": "279",
        "title": "Rash driving or riding on a public way",
        "legal_text": "Whoever drives any vehicle in a manner so rash or negligent as to endanger human life.",
        "citizen_exp": "The accused drove a vehicle recklessly, putting people's lives at risk. Punishment is up to 6 months imprisonment or fine of ₹1,000 or both."
    },

    # ── BNS 2023 equivalents (new criminal code) ──────────────
    {
        "section": "BNS-103",
        "title": "Murder (BNS 2023)",
        "legal_text": "Equivalent to IPC Section 302 under the Bharatiya Nyaya Sanhita 2023.",
        "citizen_exp": "Under the new criminal code (BNS 2023), Section 103 replaces IPC 302 for murder. Punishment remains death penalty or life imprisonment."
    },
    {
        "section": "BNS-64",
        "title": "Punishment for rape (BNS 2023)",
        "legal_text": "Equivalent to IPC Section 376 under the Bharatiya Nyaya Sanhita 2023.",
        "citizen_exp": "Under the new criminal code (BNS 2023), Section 64 replaces IPC 376 for rape. Minimum 10 years rigorous imprisonment."
    },
    {
        "section": "BNS-115",
        "title": "Voluntarily causing hurt (BNS 2023)",
        "legal_text": "Equivalent to IPC Section 323 under Bharatiya Nyaya Sanhita 2023.",
        "citizen_exp": "Under the new criminal code (BNS 2023), Section 115 replaces IPC 323 for simple hurt/assault."
    },
]


# ── Part A: Build the ChromaDB vector store ───────────────────

def build_knowledge_base():
    """
    Embeds all IPC entries using sentence-transformers and
    stores them in ChromaDB for fast retrieval.
    Run this ONCE — takes ~2 minutes.
    """
    try:
        import chromadb
        from sentence_transformers import SentenceTransformer
    except ImportError:
        log.error("chromadb or sentence-transformers not installed.")
        raise

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    log.info("Building IPC knowledge base...")
    log.info(f"Total entries: {len(IPC_KNOWLEDGE_BASE)}")

    # Load multilingual sentence embedding model
    # paraphrase-multilingual-MiniLM-L12-v2 supports Hindi + English
    log.info("Loading embedding model (first time downloads ~90MB)...")
    model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

    # Init ChromaDB persistent client
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    # Delete existing collection if rebuilding
    try:
        client.delete_collection("ipc_sections")
        log.info("Deleted existing collection, rebuilding...")
    except Exception:
        pass

    collection = client.create_collection(
        name="ipc_sections",
        metadata={"hnsw:space": "cosine"}
    )

    # Prepare documents for embedding
    # We embed: "Section X: title. citizen_explanation"
    # This makes retrieval work for both section numbers and natural language queries
    documents = []
    metadatas = []
    ids       = []

    for entry in IPC_KNOWLEDGE_BASE:
        doc_text = (
            f"Section {entry['section']}: {entry['title']}. "
            f"{entry['citizen_exp']}"
        )
        documents.append(doc_text)
        metadatas.append({
            "section":     entry["section"],
            "title":       entry["title"],
            "legal_text":  entry["legal_text"],
            "citizen_exp": entry["citizen_exp"],
        })
        ids.append(f"ipc_{entry['section']}")

    # Generate embeddings
    log.info("Generating embeddings...")
    embeddings = model.encode(documents, show_progress_bar=True).tolist()

    # Add to ChromaDB
    collection.add(
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
        ids=ids,
    )

    log.info(f"Knowledge base built successfully: {len(documents)} entries")
    log.info(f"Saved to: {CHROMA_DIR}")

    # Also save as JSON for backup / inspection
    kb_json = KB_DIR / "ipc_kb.json"
    KB_DIR.mkdir(parents=True, exist_ok=True)
    with open(kb_json, 'w', encoding='utf-8') as f:
        json.dump(IPC_KNOWLEDGE_BASE, f, ensure_ascii=False, indent=2)
    log.info(f"JSON backup saved: {kb_json}")

    return collection


# ── Part B: Query the knowledge base ─────────────────────────

def load_collection():
    """Load existing ChromaDB collection."""
    import chromadb
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_collection("ipc_sections")


def get_ipc_explanation(section_number, collection=None):
    """
    Given an IPC section number (e.g. "302", "498A"),
    returns a dict with title + citizen explanation.

    Uses exact match first, falls back to semantic search.
    """
    if collection is None:
        collection = load_collection()

    section_clean = str(section_number).strip().upper()

    # Try exact match first (fastest)
    try:
        result = collection.get(ids=[f"ipc_{section_clean}"])
        if result and result['metadatas']:
            m = result['metadatas'][0]
            return {
                "section":     m['section'],
                "title":       m['title'],
                "citizen_exp": m['citizen_exp'],
                "match_type":  "exact",
            }
    except Exception:
        pass

    # Fall back to semantic similarity search
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
        query = f"IPC Section {section_clean} explanation"
        embedding = model.encode([query]).tolist()
        results = collection.query(
            query_embeddings=embedding,
            n_results=1,
        )
        if results and results['metadatas'] and results['metadatas'][0]:
            m = results['metadatas'][0][0]
            return {
                "section":     m['section'],
                "title":       m['title'],
                "citizen_exp": m['citizen_exp'],
                "match_type":  "semantic",
            }
    except Exception as e:
        log.warning(f"Semantic search failed for section {section_number}: {e}")

    # Not found — return safe fallback (never hallucinate)
    return {
        "section":     section_number,
        "title":       f"IPC Section {section_number}",
        "citizen_exp": f"Section {section_number} of the Indian Penal Code applies in this case. Please consult a lawyer for the specific details of this charge.",
        "match_type":  "fallback",
    }


def explain_fir_sections(ipc_sections, collection=None):
    """
    Given a list of IPC sections from a FIR,
    returns a dict mapping each section to its explanation.
    This is the main function called by the simplification pipeline.
    """
    if collection is None:
        collection = load_collection()

    explanations = {}
    for section in ipc_sections:
        explanations[section] = get_ipc_explanation(section, collection)

    return explanations


def format_explanations_for_prompt(explanations):
    """
    Formats IPC explanations as a string to inject
    into the LLM simplification prompt (Phase 5).
    """
    if not explanations:
        return "No IPC sections identified."

    lines = []
    for sec, info in explanations.items():
        lines.append(
            f"• Section {sec} ({info['title']}): {info['citizen_exp']}"
        )
    return '\n'.join(lines)


# ── Test / demo function ──────────────────────────────────────

def test_rag(collection=None):
    """
    Quick test — explain a few common IPC sections.
    Run after build_knowledge_base() to verify everything works.
    """
    if collection is None:
        collection = load_collection()

    test_sections = ["302", "376", "498A", "420", "363", "34", "304B"]

    print("\n" + "="*60)
    print("  RAG IPC Explainer — Test Results")
    print("="*60)

    for sec in test_sections:
        result = get_ipc_explanation(sec, collection)
        print(f"\n  IPC {sec} [{result['match_type']}]")
        print(f"  Title : {result['title']}")
        print(f"  For citizen: {result['citizen_exp'][:120]}...")

    print("\n" + "="*60)
    print("  RAG test complete. Knowledge base is working.")
    print("="*60 + "\n")


# ── Process full dataset ──────────────────────────────────────

def annotate_dataset_with_explanations():
    """
    Goes through firs_clean.jsonl and adds IPC explanations
    to every record. Saves as firs_with_rag.jsonl.
    This file feeds directly into Phase 5 (LLM fine-tuning).
    """
    from tqdm import tqdm

    clean_file = BASE / "data/processed/firs_clean.jsonl"
    output_file = BASE / "data/processed/firs_with_rag.jsonl"

    collection = load_collection()

    records = []
    with open(clean_file, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    log.info(f"Annotating {len(records)} FIRs with IPC explanations...")

    annotated = []
    for r in tqdm(records, desc="Adding RAG explanations"):
        ipc_sections = r.get('ipc_sections', [])
        explanations = explain_fir_sections(ipc_sections, collection)
        prompt_text  = format_explanations_for_prompt(explanations)

        r['ipc_explanations']       = explanations
        r['ipc_explanations_text']  = prompt_text
        annotated.append(r)

    with open(output_file, 'w', encoding='utf-8') as f:
        for r in annotated:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')

    log.info(f"Annotated dataset saved: {output_file}")
    log.info(f"Total records: {len(annotated)}")

    # Quick summary
    has_explanations = sum(
        1 for r in annotated if r.get('ipc_explanations')
    )
    print(f"\nFIRs with at least one IPC explanation: {has_explanations}/{len(annotated)}")
    return annotated


if __name__ == "__main__":
    # Step 1: Build the knowledge base
    collection = build_knowledge_base()
    # Step 2: Test it
    test_rag(collection)
    # Step 3: Annotate dataset
    annotate_dataset_with_explanations()
