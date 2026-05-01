"""
FIR-Simplify — Setup & Configuration
=====================================
Run this first before using any other module.
Sets up folder structure and validates API keys.
"""

import os
import sys
from pathlib import Path

def check_requirements():
    """Check all required packages are installed."""
    required = [
        "transformers", "datasets", "chromadb",
        "sentence_transformers", "gradio",
        "rouge_score", "bert_score", "textstat",
        "langdetect", "tqdm", "pandas", "numpy"
    ]
    missing = []
    for pkg in required:
        try:
            __import__(pkg.replace("-", "_"))
        except ImportError:
            missing.append(pkg)

    if missing:
        print(f"Missing packages: {', '.join(missing)}")
        print("Run: pip install -r requirements.txt")
        return False
    print("All packages installed.")
    return True


def check_api_keys():
    """Validate required API keys are set."""
    keys = {
        "GEMINI_API_KEY": "Gemini (aistudio.google.com/app/apikey)",
        "IK_API_TOKEN":   "Indian Kanoon (api.indiankanoon.org)",
    }
    missing = []
    for key, source in keys.items():
        val = os.environ.get(key, "")
        if not val or val == f"your_{key.lower()}_here":
            missing.append(f"  {key} — get at {source}")
        else:
            print(f"  {key}: set ✓")

    if missing:
        print("\nMissing API keys:")
        for m in missing:
            print(m)
        print("\nSet them with:")
        print('  export GEMINI_API_KEY="your_key"')
        print('  export IK_API_TOKEN="your_token"')
        return False
    return True


def create_folders(base="."):
    """Create project folder structure."""
    folders = [
        "data/raw", "data/processed", "data/annotated",
        "data/ipc_knowledge_base", "data/chroma_db",
        "models/ner_model", "results", "logs",
    ]
    for f in folders:
        Path(base, f).mkdir(parents=True, exist_ok=True)
    print(f"Folders created under: {Path(base).resolve()}")


if __name__ == "__main__":
    print("FIR-Simplify Setup")
    print("=" * 40)
    print("\nChecking packages...")
    check_requirements()
    print("\nChecking API keys...")
    check_api_keys()
    print("\nCreating folders...")
    create_folders()
    print("\nSetup complete. Run notebooks in order: 01 → 02 → 03 → 04 → 05 → 06 → 07")
