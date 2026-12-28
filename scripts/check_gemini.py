"""
check_gemini.py - tests Google's API directly (no CrewAI), one model at a time.
Run from the project folder:   python scripts/check_gemini.py
It never prints your key.
"""
import os
import time

import requests
from dotenv import load_dotenv

load_dotenv()
KEY = os.environ.get("GEMINI_API_KEY", "")
HEADERS = {"x-goog-api-key": KEY}  # key goes in a header, so it can never show up in an error message
BASE = "https://generativelanguage.googleapis.com/v1beta"
print("key present:", bool(KEY))


def timed(label, call):
    start = time.time()
    try:
        r = call()
        print(f"{label}: HTTP {r.status_code} in {time.time() - start:.1f}s")
        return r
    except Exception as e:
        print(f"{label}: {type(e).__name__} after {time.time() - start:.1f}s")
        return None


timed("list models", lambda: requests.get(f"{BASE}/models", headers=HEADERS, timeout=20))

body = {"contents": [{"parts": [{"text": "Reply with the single word: ok"}]}]}
for model in ["gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.6-flash"]:
    r = timed(model, lambda: requests.post(f"{BASE}/models/{model}:generateContent",
                                           headers=HEADERS, json=body, timeout=40))
    if r is not None:
        print("    ", r.text[:160].replace("\n", " "))
