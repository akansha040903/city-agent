"""
check_setup.py - finds out WHY the app is slow or failing.
Run it from the project folder:   python scripts/check_setup.py

It tests three things, one at a time, with timers:
  1) is .env loaded and is a key present?
  2) can we reach the LLM? (gives up after 45 seconds)
  3) can we reach NYC Open Data? (a catalog search)
"""
import os
import sys
import threading
import time

from dotenv import load_dotenv

load_dotenv()

print("1) .env file")
model = os.environ.get("LLM_MODEL")
print("   LLM_MODEL =", model)
for key in ("GEMINI_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
    print(f"   {key} is set:", bool(os.environ.get(key)))

print("\n2) LLM call (waits up to 45 seconds)")
result = {}


def ask():
    try:
        from crewai import LLM
        result["reply"] = LLM(model=model, temperature=0).call("Reply with the single word: ok")
    except Exception as e:  # show the real error instead of hiding it
        result["error"] = f"{type(e).__name__}: {str(e)[:600]}"


start = time.time()
worker = threading.Thread(target=ask, daemon=True)
worker.start()
worker.join(timeout=45)
if worker.is_alive():
    print("   TIMEOUT: the model did not answer in 45 seconds.")
    print("   Likely causes: rate limit, wrong model name, or the request is blocked.")
elif "error" in result:
    print("   ERROR:", result["error"])
else:
    print(f"   OK in {time.time() - start:.1f}s -> {str(result['reply'])[:100]}")

print("\n3) NYC Open Data")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
import tools  # noqa: E402

start = time.time()
out = tools.search_catalog("noise")
print(f"   finished in {time.time() - start:.1f}s")
print("  ", out[:300].replace("\n", "\n   "))

sys.stdout.flush()
os._exit(0)  # do not wait for a hung LLM thread
