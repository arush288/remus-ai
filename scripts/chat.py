"""Local REMUS terminal chat with a clean UI and explicit learning."""
import argparse
import ctypes
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from remus.inference.generate import load, generate
from remus.knowledge import search_knowledge, search_qa, rebuild_index, INDEX_PATH

RESET = "\033[0m"
CYAN = "\033[96m"
PURPLE = "\033[95m"
DIM = "\033[90m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
BOLD = "\033[1m"

def enable_terminal_colors():
    """Enable ANSI escape processing in modern Windows terminals."""
    if os.name != "nt":
        return bool(getattr(sys.stdout, "isatty", lambda: False)())
    try:
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
        mode = ctypes.c_uint()
        if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            return False
        return bool(kernel32.SetConsoleMode(handle, mode.value | 0x0004))
    except (AttributeError, OSError):
        return False

COLOR_ENABLED = enable_terminal_colors()

def paint(code, value):
    return f"{code}{value}{RESET}" if COLOR_ENABLED else str(value)

def run_script(*args):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    subprocess.check_call([sys.executable, *args], cwd=ROOT, env=env)

def banner():
    print()
    print(paint(PURPLE, "  ██████╗ ███████╗███╗   ███╗██╗   ██╗███████╗"))
    print(paint(PURPLE, "  ██╔══██╗██╔════╝████╗ ████║██║   ██║██╔════╝"))
    print(paint(PURPLE, "  ██████╔╝█████╗  ██╔████╔██║██║   ██║███████╗"))
    print(paint(PURPLE, "  ██╔══██╗██╔══╝  ██║╚██╔╝██║██║   ██║╚════██║"))
    print(paint(PURPLE, "  ██║  ██║███████╗██║ ╚═╝ ██║╚██████╔╝███████║"))
    print(paint(PURPLE, "  ╚═╝  ╚═╝╚══════╝╚═╝     ╚═╝ ╚═════╝ ╚══════╝"))
    print(paint(CYAN + BOLD, "                 YOUR LOCAL AI"))
    print(paint(DIM, "  From-scratch model  •  Local knowledge  •  Private chat"))
    print()

def help_text():
    print(paint(CYAN, "COMMANDS"))
    print("  /help          Show commands")
    print("  /teach         Save an approved question/answer example")
    print("  /train         Retrain the tiny model (confirmation required)")
    print("  /index         Rebuild the local knowledge index")
    print("  /knowledge     Show indexed knowledge status")
    print("  /exit          Close REMUS")
    print()

p = argparse.ArgumentParser()
p.add_argument("--checkpoint", default="checkpoints/latest.pt")
p.add_argument("--tokenizer", default="artifacts/tokenizer.json")
a = p.parse_args()

try:
    model, tok, dev = load(a.checkpoint, a.tokenizer)
except Exception as exc:
    print(paint(YELLOW, f"[startup] Could not load model: {exc}"))
    raise

try:
    count = rebuild_index()
    print(paint(DIM, f"[knowledge] Indexed {count} local text chunks."))
except Exception as exc:
    print(paint(YELLOW, f"[knowledge] Index unavailable: {exc}"))

banner()
print(paint(GREEN, f"  READY  |  device: {dev}"))
print(paint(YELLOW, "  EXPERIMENTAL: this tiny from-scratch model may produce incoherent text."))
print(paint(DIM, "  Type a message, or /help for commands."))
print()

while True:
    try:
        q = input(paint(CYAN + BOLD, "YOU  > ")).strip()
    except (EOFError, KeyboardInterrupt):
        print("\n" + paint(DIM, "REMUS session closed."))
        break
    if not q:
        continue
    if q == "/exit":
        print(paint(DIM, "REMUS session closed."))
        break
    if q == "/help":
        help_text()
        continue
    if q == "/knowledge":
        if INDEX_PATH.exists():
            lines = sum(1 for _ in INDEX_PATH.open(encoding="utf-8"))
            print(paint(GREEN, f"[knowledge] {lines} local text chunks indexed."))
        else:
            print(paint(YELLOW, "[knowledge] No index yet. Add .txt/.md files under data/knowledge and use /index."))
        continue
    if q == "/generate":
        prompt = input("Prompt for experimental model: ").strip()
        if prompt:
            try:
                answer = generate(model, tok, dev, prompt)
                print(paint(PURPLE + BOLD, "RAW MODEL > ") + answer + "\n")
            except Exception as exc:
                print(paint(YELLOW, f"[error] Generation failed: {exc}"))
        continue
    if q == "/index":
        try:
            count = rebuild_index()
            print(paint(GREEN, f"[knowledge] Indexed {count} chunks."))
        except Exception as exc:
            print(paint(YELLOW, f"[knowledge] Could not build index: {exc}"))
        continue
    if q == "/teach":
        question = input("Example question: ").strip()
        answer = input("Your ideal answer: ").strip()
        if question and answer:
            run_script("scripts/add_knowledge.py", "--question", question, "--answer", answer)
            count = rebuild_index()
            print(paint(GREEN, f"[saved] Example stored and local index refreshed ({count} chunks)."))
        else:
            print(paint(YELLOW, "[skipped] Both fields are required."))
        continue
    if q == "/train":
        confirm = input("This runs 400 small CPU steps, resumes existing weights, and saves checkpoints. Type TRAIN to confirm: ")
        if confirm != "TRAIN":
            print(paint(YELLOW, "[cancelled] Existing checkpoint kept."))
            continue
        run_script("scripts/prepare_data.py")
        # Keep the existing tokenizer so checkpoint vocabulary dimensions remain compatible.
        run_script("scripts/train.py", "--config", "configs/tiny.yaml", "--data", "data/train.txt")
        count = rebuild_index()
        model, tok, dev = load(a.checkpoint, a.tokenizer)
        print(paint(GREEN, f"[done] New local checkpoint loaded; knowledge index refreshed ({count} chunks)."))
        continue

    lowered = q.lower().strip(" .!?")
    if lowered in {"hi", "hello", "hey", "good morning", "good afternoon", "good evening"}:
        print(paint(PURPLE + BOLD, "REMUS > ") + "Hello! I'm REMUS, your experimental local assistant. What would you like to explore?\n")
        continue
    if lowered in {"thanks", "thank you", "thx"}:
        print(paint(PURPLE + BOLD, "REMUS > ") + "You're welcome!\n")
        continue

    if lowered in {"what are you doing", "what are u doing", "wyd"}:
        print(paint(PURPLE + BOLD, "REMUS > ") + "I am running locally, waiting for your message, and searching my local knowledge files when you ask a question. My tiny neural model is still experimental.\n")
        continue
    if lowered in {"who are you", "what are you"}:
        print(paint(PURPLE + BOLD, "REMUS > ") + "I am REMUS, an experimental local assistant built with a small Transformer trained from random initialization, a custom tokenizer, and local document retrieval. I do not yet have the abilities of a large pretrained assistant.\n")
        continue
    if lowered in {"what can you do", "what can u do", "help me"}:
        print(paint(PURPLE + BOLD, "REMUS > ") + "I can search local text files, save approved examples with /teach, rebuild my index with /index, and show experimental model text with /generate. I cannot reliably answer every general question yet.\n")
        continue
    # Prefer curated question/answer examples over arbitrary document chunks.
    qa = search_qa(q, limit=1)
    if qa:
        item = qa[0]
        print(paint(PURPLE + BOLD, "REMUS > ") + item["answer"])
        print(paint(DIM, "Source: " + item["source"] + "\n"))
        continue

    # Broad one-word prompts are not meaningful document searches.
    query_terms = [word for word in q.lower().split() if any(ch.isalpha() for ch in word) and len(word) > 2]
    if len(query_terms) >= 2:
        notes = search_knowledge(q, limit=1)
        if notes:
            note = notes[0]
            print(paint(PURPLE + BOLD, "REMUS LOCAL KNOWLEDGE >"))
            print(paint(DIM, "[" + note["source"] + "]"))
            print(note["text"] + "\n")
            print(paint(DIM, "Retrieved source passage, not a generated answer. Ask a more specific question for a closer match.\n"))
            continue
    print(paint(YELLOW, "REMUS > I don't have a reliable local note for that yet. Use /teach to add an approved example, then /index. The tiny neural model is experimental; /generate shows its raw output.\n"))
    continue

