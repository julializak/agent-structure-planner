"""OpenAI chat wrapper: disk cache, retries, token counts.

chat() returns {"text", "prompt_tokens", "completion_tokens", "cached"}.
A cached reply keeps the token counts of the original call, so a run's token
total is the same whether or not it came from the cache.
"""
import hashlib
import json
import os
import random
import threading
import time

import openai
from dotenv import load_dotenv

from src.config import ROOT, load_config, path

_client = None
_lock = threading.Lock()
# Tokens actually sent to the API in this process (cache hits not counted).
spent = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}
RETRYABLE = (openai.RateLimitError, openai.APIConnectionError,
             openai.APITimeoutError, openai.InternalServerError)


def client():
    global _client
    with _lock:
        if _client is None:
            load_dotenv(ROOT / ".env")
            _client = openai.OpenAI()
    return _client


def cache_key(model, messages, temperature, max_tokens):
    blob = json.dumps([model, messages, temperature, max_tokens], sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def chat(messages, model=None, temperature=None, max_tokens=None, cfg=None):
    cfg = cfg or load_config()
    m = cfg["models"]
    model = model or m["task_model"]
    temperature = m["temperature"] if temperature is None else temperature
    max_tokens = max_tokens or m["max_tokens"]

    key = cache_key(model, messages, temperature, max_tokens)
    file = path(cfg, "cache") / key[:2] / f"{key}.json"
    if file.exists():
        hit = json.loads(file.read_text(encoding="utf-8"))
        return {**hit, "cached": True}

    retries = cfg["run"]["max_retries"]
    for attempt in range(retries + 1):
        try:
            resp = client().chat.completions.create(
                model=model, messages=messages,
                temperature=temperature, max_completion_tokens=max_tokens,
            )
            break
        except RETRYABLE:
            if attempt == retries:
                raise
            time.sleep(2 ** attempt + random.random())

    out = {
        "text": resp.choices[0].message.content or "",
        "prompt_tokens": resp.usage.prompt_tokens,
        "completion_tokens": resp.usage.completion_tokens,
        "model": model,
    }
    with _lock:
        spent["prompt_tokens"] += out["prompt_tokens"]
        spent["completion_tokens"] += out["completion_tokens"]
        spent["calls"] += 1
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(out), encoding="utf-8")
    os.replace(tmp, file)
    return {**out, "cached": False}


def cost(prompt_tokens, completion_tokens, model, cfg):
    p = cfg["prices"][model]
    return (prompt_tokens * p["prompt"] + completion_tokens * p["completion"]) / 1e6
