"""
Downloads Qwen3-4B GGUF files (Q4_K_M and Q8_0) from HuggingFace.
Run this once before phase1/infer.py.
"""

from pathlib import Path
from huggingface_hub import hf_hub_download

MODELS_DIR = Path(__file__).parent.parent / "models"
MODELS_DIR.mkdir(exist_ok=True)

# Qwen3-4B GGUFs — hosted by bartowski, widely used and well-maintained
REPO = "bartowski/Qwen_Qwen3-4B-GGUF"

FILES = {
    "q4": ("Qwen_Qwen3-4B-Q4_K_M.gguf", "qwen3-4b-q4_k_m.gguf"),
    "q8": ("Qwen_Qwen3-4B-Q8_0.gguf", "qwen3-4b-q8_0.gguf"),
}

def download(quant: str):
    src_name, dest_name = FILES[quant]
    dest = MODELS_DIR / dest_name
    if dest.exists():
        print(f"{dest_name} already exists, skipping.")
        return dest

    print(f"Downloading {quant.upper()} ({src_name}) ...")
    path = hf_hub_download(
        repo_id=REPO,
        filename=src_name,
        local_dir=str(MODELS_DIR),
        local_dir_use_symlinks=False,
    )
    downloaded = Path(path)
    if downloaded != dest:
        downloaded.rename(dest)
    print(f"Saved to {dest}")
    return dest


if __name__ == "__main__":
    import sys
    targets = sys.argv[1:] if sys.argv[1:] else ["q4", "q8"]
    for t in targets:
        if t not in FILES:
            print(f"Unknown quantization '{t}'. Choose from: {list(FILES)}")
            sys.exit(1)
        download(t)
    print("\nDone. Run: python phase1/infer.py q4")
