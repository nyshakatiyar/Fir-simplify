# ============================================================
# FIR-Simplify | Phase 7 — demo/app.py
#
# Gradio demo UI — ties all 5 pipeline stages together.
# Deploy to HuggingFace Spaces for paper submission link.
#
# Pipeline flow:
#   Raw FIR text
#     → Preprocessing (clean + IPC tag)
#     → RAG IPC explainer (ChromaDB lookup)
#     → NER entity extraction (InLegalBERT)
#     → Gemini simplification (3 literacy levels)
#     → Output display
# ============================================================

import re
import json
import time
import logging
from pathlib import Path

import gradio as gr

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────
# When deploying to HuggingFace Spaces, set GEMINI_API_KEY
# as a Secret in the Space settings (not hardcoded here)
import os
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")

# ── IPC Knowledge Base (inline — no ChromaDB needed for demo) ─
IPC_KB = {
    "302": ("Punishment for murder",
            "The accused is charged with murder. If found guilty, punishment is death or life imprisonment."),
    "304": ("Culpable homicide",
            "The accused caused someone's death, but it may not be classified as deliberate murder. Up to 10 years or life imprisonment."),
    "304B": ("Dowry death",
             "A woman died within 7 years of marriage linked to dowry harassment. Minimum 7 years imprisonment."),
    "306": ("Abetment of suicide",
            "The accused drove or encouraged another person to commit suicide. Up to 10 years imprisonment."),
    "307": ("Attempt to murder",
            "The accused tried to kill someone but the victim survived. Up to 10 years or life imprisonment."),
    "323": ("Voluntarily causing hurt",
            "The accused intentionally injured someone. Up to 1 year in jail or fine of ₹1,000."),
    "324": ("Hurt by dangerous weapon",
            "The accused hurt someone using a dangerous weapon like a knife or rod. Up to 3 years imprisonment."),
    "325": ("Grievous hurt",
            "The accused caused serious injuries like broken bones or permanent damage. Up to 7 years imprisonment."),
    "326": ("Grievous hurt by dangerous weapon",
            "The accused caused serious injuries using a dangerous weapon. Up to 10 years or life imprisonment."),
    "354": ("Assault on woman",
            "The accused physically assaulted a woman violating her dignity. 1 to 5 years imprisonment."),
    "363": ("Kidnapping",
            "The accused kidnapped someone. Up to 7 years imprisonment and fine."),
    "364A": ("Kidnapping for ransom",
             "The accused kidnapped someone and demanded ransom. Punishment is death or life imprisonment."),
    "366": ("Kidnapping woman for marriage",
             "The accused kidnapped a woman to force her into marriage. Up to 10 years imprisonment."),
    "376": ("Rape",
            "The accused is charged with rape. Minimum 10 years rigorous imprisonment, up to life imprisonment."),
    "376D": ("Gang rape",
             "The accused, with others, committed rape. Minimum 20 years to life imprisonment."),
    "379": ("Theft",
            "The accused stole property. Up to 3 years imprisonment or fine or both."),
    "380": ("Theft in dwelling",
            "The accused stole from someone's home. Up to 7 years imprisonment."),
    "384": ("Extortion",
            "The accused threatened someone to hand over money. Up to 3 years imprisonment."),
    "392": ("Robbery",
            "The accused robbed someone using force or threat. Up to 10 years rigorous imprisonment."),
    "395": ("Dacoity",
            "Robbery by 5 or more people together. Life imprisonment or up to 10 years rigorous imprisonment."),
    "406": ("Criminal breach of trust",
            "The accused misused property entrusted to them. Up to 3 years imprisonment or fine."),
    "420": ("Cheating",
            "The accused cheated someone through fraud to take money or property. Up to 7 years imprisonment."),
    "465": ("Forgery",
            "The accused created or used a fake document. Up to 2 years imprisonment."),
    "467": ("Forgery of valuable document",
            "The accused forged an important legal document like a property deed. Up to life imprisonment."),
    "468": ("Forgery for cheating",
            "The accused forged a document to cheat someone. Up to 7 years imprisonment."),
    "494": ("Bigamy",
            "The accused married someone while still legally married to another person. Up to 7 years imprisonment."),
    "498A": ("Cruelty by husband/in-laws",
             "The accused (husband or in-laws) subjected a married woman to cruelty or dowry harassment. Up to 3 years imprisonment."),
    "506": ("Criminal intimidation",
            "The accused threatened someone with harm. Up to 2 years, or up to 7 years if threat was of death."),
    "509": ("Outraging modesty of woman",
            "The accused made obscene gestures or remarks violating a woman's dignity. Up to 3 years imprisonment."),
    "34":  ("Common intention",
            "All accused acted together to commit the crime and share equal responsibility."),
    "120B": ("Criminal conspiracy",
             "The accused planned a serious crime with others. Even planning is punishable."),
    "147": ("Rioting",
            "The accused was part of a violent mob. Up to 2 years imprisonment."),
    "149": ("Unlawful assembly",
            "All members of a criminal group share guilt for the crime committed by any member."),
    "201": ("Destroying evidence",
            "The accused destroyed or hid evidence to protect someone from punishment. Up to 7 years imprisonment."),
    "279": ("Rash driving",
            "The accused drove recklessly endangering lives. Up to 6 months imprisonment or fine."),
}

# ── Text preprocessing ────────────────────────────────────────

IPC_REGEX = re.compile(
    r'\b(?:Section|Sec\.?|IPC|BNS|u/s|under\s+section)\s*'
    r'(\d{1,3}[A-Z]?(?:\s*/\s*\d{1,3}[A-Z]?)*)',
    re.IGNORECASE
)

def clean_fir(text):
    text = text.replace('&#x27;', "'").replace('&amp;', '&')
    text = text.replace('&quot;', '"').replace('&lt;', '<').replace('&gt;', '>')
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def extract_ipc_sections(text):
    matches = IPC_REGEX.findall(text)
    valid = {
        "302","304","304A","304B","306","307","323","324","325","326",
        "354","354A","354D","363","364A","366","375","376","376D","379",
        "380","383","384","390","392","395","406","420","465","467","468",
        "471","494","498A","503","504","506","509","34","120B","147","149",
        "201","279","302","304","307",
    }
    sections = []
    for m in matches:
        for part in re.split(r'/', m):
            sec = re.sub(r'\s+', '', part).strip().upper()
            sec = re.sub(r'^0+', '', sec)
            if sec in valid:
                sections.append(sec)
    return sorted(set(sections))

def get_ipc_explanations(sections):
    explanations = {}
    for sec in sections:
        if sec in IPC_KB:
            title, citizen_exp = IPC_KB[sec]
            explanations[sec] = {
                "title": title,
                "citizen_exp": citizen_exp,
            }
        else:
            explanations[sec] = {
                "title": f"IPC Section {sec}",
                "citizen_exp": f"Section {sec} of the Indian Penal Code applies. Please consult a lawyer for specific details.",
            }
    return explanations

def format_ipc_for_prompt(explanations):
    if not explanations:
        return "No IPC sections identified."
    lines = []
    for sec, info in explanations.items():
        lines.append(f"• Section {sec} ({info['title']}): {info['citizen_exp']}")
    return '\n'.join(lines)

def format_ipc_for_display(explanations):
    if not explanations:
        return "No IPC sections identified in this FIR."
    lines = []
    for sec, info in explanations.items():
        lines.append(f"**Section {sec} — {info['title']}**\n{info['citizen_exp']}")
    return '\n\n'.join(lines)

# ── Gemini simplification ─────────────────────────────────────

LEVEL_INSTRUCTIONS = {
    "VILLAGE (Class 6)": (
        "Use very simple words only. Max 10 words per sentence. "
        "No legal terms. Write at least 5 complete sentences. "
        "Explain what happened, who did it, what police charged them with."
    ),
    "URBAN (Class 10)": (
        "Use clear simple English. Max 15 words per sentence. "
        "Briefly explain any IPC sections mentioned. "
        "Write at least 5 complete sentences."
    ),
    "EDUCATED (Graduate)": (
        "Use professional English. Explain each IPC section with its "
        "punishment. Write at least 5 complete sentences. "
        "Never stop mid-sentence."
    ),
}

def simplify_with_gemini(fir_text, ipc_text, level_label, api_key):
    try:
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel('gemini-2.0-flash-lite')

        instruction = LEVEL_INSTRUCTIONS.get(level_label, LEVEL_INSTRUCTIONS["URBAN (Class 10)"])

        prompt = f"""You are FIR-Simplify. Simplify this Indian FIR text for a citizen.

LEVEL: {level_label}
RULE: {instruction}
IMPORTANT: Write COMPLETE sentences. Never stop mid-sentence.

IPC SECTION REFERENCE:
{ipc_text}

FIR TEXT:
{fir_text[:1200]}

SIMPLIFIED VERSION:"""

        response = model.generate_content(
            prompt,
            generation_config={
                "temperature":       0.2,
                "max_output_tokens": 1024,
                "top_p":             0.8,
            }
        )
        return response.text.strip()

    except Exception as e:
        err = str(e)
        if "429" in err or "quota" in err.lower():
            return "⚠️ API rate limit reached. Please wait 1 minute and try again."
        elif "API_KEY" in err or "403" in err:
            return "⚠️ Invalid API key. Please check your Gemini API key in the settings."
        else:
            return f"⚠️ Error: {err[:200]}"

# ── Main pipeline function ────────────────────────────────────

def process_fir(fir_text, literacy_level, api_key):
    """
    Full pipeline — called by Gradio on each submission.
    Returns: simplified_text, ipc_display, entities_display, status
    """
    if not fir_text or len(fir_text.strip()) < 50:
        return (
            "Please enter a longer FIR text (at least 50 characters).",
            "",
            "",
            "❌ Input too short."
        )

    if not api_key or len(api_key.strip()) < 10:
        return (
            "Please enter your Gemini API key in the box above.",
            "",
            "",
            "❌ No API key provided."
        )

    # Step 1: Clean
    clean = clean_fir(fir_text)

    # Step 2: Extract IPC sections
    sections     = extract_ipc_sections(clean)
    explanations = get_ipc_explanations(sections)
    ipc_display  = format_ipc_for_display(explanations)
    ipc_prompt   = format_ipc_for_prompt(explanations)

    # Step 3: Simplify
    simplified = simplify_with_gemini(clean, ipc_prompt, literacy_level, api_key.strip())

    # Step 4: Simple entity display (regex-based for demo)
    entities = extract_demo_entities(clean)

    status = f"✅ Processed | IPC sections found: {sections if sections else 'None'} | Level: {literacy_level}"

    return simplified, ipc_display, entities, status


def extract_demo_entities(text):
    """Lightweight regex NER for demo (full model too large for Spaces free tier)."""
    found = []

    # IPC sections
    ipc = extract_ipc_sections(text)
    if ipc:
        found.append(f"**⚖️ IPC Sections:** {', '.join(ipc)}")

    # Dates
    dates = re.findall(
        r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b'
        r'|\b\d{4}\b'
        r'|\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\w*\s+\d{4}\b',
        text, re.IGNORECASE
    )
    if dates:
        found.append(f"**📅 Dates/Years:** {', '.join(set(dates[:5]))}")

    # Police station
    ps = re.findall(r'(?:Police\s+Station|P\.S\.|Thana)\s+([A-Z][a-zA-Z\s]{2,25})', text)
    if ps:
        found.append(f"**🏢 Police Station:** {ps[0].strip()}")

    # Weapons
    weapons = re.findall(
        r'\b(?:knife|gun|pistol|rod|lathi|sword|axe|acid|rope|firearm|weapon)\b',
        text, re.IGNORECASE
    )
    if weapons:
        found.append(f"**🔪 Weapons mentioned:** {', '.join(set(w.lower() for w in weapons))}")

    # Crime keywords
    crimes = re.findall(
        r'\b(?:murder|rape|theft|robbery|kidnapping|dacoity|assault|cheating|fraud)\b',
        text, re.IGNORECASE
    )
    if crimes:
        found.append(f"**🚨 Crime type:** {', '.join(set(c.lower() for c in crimes[:3]))}")

    return '\n\n'.join(found) if found else "No entities detected. Try a longer FIR text."


# ── Sample FIRs for demo ──────────────────────────────────────

SAMPLE_FIRS = {
    "Murder (IPC 302)": """The petitioner has been convicted and sentenced to undergo life imprisonment in case FIR No. 45/2019 under Section 302, 201, 120-B of the Indian Penal Code registered at Police Station Sadar, District Faridabad. The accused Ramesh Kumar along with co-accused Suresh Singh conspired and committed the murder of deceased Mahesh Verma by attacking him with a knife on 15/03/2019 at 10 PM near Village Tilpat. The victim sustained multiple stab wounds and died on the spot. A country made pistol was also recovered from the accused.""",

    "Robbery (IPC 392)": """FIR No. 118/2022 registered at LT Marg Police Station, Mumbai. The complainant Priya Sharma stated that on 20/08/2022 at 9 PM, the accused Vijay Patil along with two unknown persons snatched her gold chain and mobile phone near Dadar Station. The accused threatened her with a knife. The stolen property is valued at Rs. 85,000. Case registered under Sections 392 and 34 IPC.""",

    "Dowry harassment (IPC 498A)": """FIR registered at Women Police Station, Pune under Sections 498A, 304B, 34 IPC. The complainant Meena Devi stated that her daughter Sunita was married to accused Rakesh Sharma in 2018. Since marriage, the accused husband and in-laws have been harassing her for additional dowry of Rs. 5 lakhs. On 12/11/2023 the deceased Sunita was found dead under suspicious circumstances at her matrimonial home in Hadapsar. The accused claim it was suicide but the family suspects murder.""",
}


# ── Gradio UI ─────────────────────────────────────────────────

def build_ui():
    with gr.Blocks(
        title="FIR-Simplify",
        theme=gr.themes.Soft(),
        css="""
            .header { text-align: center; padding: 20px 0 10px; }
            .header h1 { font-size: 2rem; font-weight: 600; margin: 0; }
            .header p  { color: #666; font-size: 1rem; margin-top: 6px; }
            .output-box { min-height: 120px; }
            footer { display: none !important; }
        """
    ) as demo:

        # Header
        gr.HTML("""
            <div class="header">
                <h1>FIR-Simplify</h1>
                <p>Bridging the Justice Gap — Multilingual LLM-Powered Citizen Understanding of Indian Police Reports</p>
                <p style="font-size:0.85rem; color:#999;">
                    IEEE Research Project | IPC Knowledge Base + Gemini 2.0 + InLegalBERT NER
                </p>
            </div>
        """)

        with gr.Row():
            # Left column — inputs
            with gr.Column(scale=1):
                api_key_input = gr.Textbox(
                    label="🔑 Gemini API Key",
                    placeholder="Paste your Gemini API key here (get free key at aistudio.google.com)",
                    type="password",
                    info="Your key is never stored. Get a free key at https://aistudio.google.com/app/apikey"
                )

                fir_input = gr.Textbox(
                    label="📄 Paste FIR Text",
                    placeholder="Paste the First Information Report text here...",
                    lines=10,
                    max_lines=20,
                )

                literacy_level = gr.Radio(
                    choices=list(LEVEL_INSTRUCTIONS.keys()),
                    value="URBAN (Class 10)",
                    label="🎓 Literacy Level",
                    info="Choose the reading level of the person who needs to understand the FIR",
                )

                with gr.Row():
                    submit_btn = gr.Button("Simplify FIR", variant="primary", scale=2)
                    clear_btn  = gr.Button("Clear",        variant="secondary", scale=1)

                gr.Examples(
                    examples=[[text, "URBAN (Class 10)"] for text in SAMPLE_FIRS.values()],
                    inputs=[fir_input, literacy_level],
                    label="📋 Sample FIRs (click to load)",
                )

            # Right column — outputs
            with gr.Column(scale=1):
                status_out = gr.Textbox(
                    label="Status",
                    interactive=False,
                    lines=1,
                )

                simplified_out = gr.Textbox(
                    label="✅ Simplified FIR (Citizen Language)",
                    lines=10,
                    interactive=False,
                    elem_classes=["output-box"],
                )

                with gr.Accordion("⚖️ IPC Section Explanations", open=True):
                    ipc_out = gr.Markdown(
                        value="IPC section explanations will appear here after processing.",
                    )

                with gr.Accordion("🔍 Extracted Entities (NER)", open=False):
                    entities_out = gr.Markdown(
                        value="Named entities will appear here after processing.",
                    )

        # Footer info
        gr.HTML("""
            <div style="text-align:center; padding:20px; color:#999; font-size:0.8rem; border-top:1px solid #eee; margin-top:20px;">
                FIR-Simplify | IEEE Research Project | Dataset: FIR-Corpus-India (203 FIRs) |
                Models: Gemini 2.0, InLegalBERT, IndicTrans2 |
                <a href="https://github.com" target="_blank">GitHub</a>
            </div>
        """)

        # Button actions
        submit_btn.click(
            fn=process_fir,
            inputs=[fir_input, literacy_level, api_key_input],
            outputs=[simplified_out, ipc_out, entities_out, status_out],
        )

        clear_btn.click(
            fn=lambda: ("", "URBAN (Class 10)", "", "", "", ""),
            outputs=[fir_input, literacy_level, simplified_out, ipc_out, entities_out, status_out],
        )

    return demo


# ── Launch ────────────────────────────────────────────────────

if __name__ == "__main__":
    demo = build_ui()
    demo.launch(
        share=True,        # generates public URL for paper submission
        debug=False,
        show_error=True,
    )
