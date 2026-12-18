"""LLM client: Ollama over HTTP with a persistent response cache, plus a mock for tests."""
import hashlib
import json
import os
import sqlite3
import threading

import requests

from .config import ROOT


class LLM:
    def __init__(self, cfg, log_path=None):
        self.cfg = cfg["llm"]
        self.lock = threading.Lock()
        self.calls = self.cached = self.invalid = 0
        self.log = open(log_path, "w", encoding="utf-8") if log_path else None
        self.db = None
        if self.cfg["backend"] == "ollama":
            (ROOT / "cache").mkdir(exist_ok=True)
            self.db = sqlite3.connect(ROOT / "cache" / "llm.sqlite", check_same_thread=False, timeout=60)
            self.db.execute("CREATE TABLE IF NOT EXISTS r (k TEXT PRIMARY KEY, v TEXT)")

    def _raw(self, prompt, schema, seed):
        if self.cfg["backend"] == "mock":
            out = {}
            for name, prop in schema["properties"].items():
                opts = prop.get("enum")
                out[name] = opts[seed % len(opts)] if opts else "mock"
            return json.dumps(out), False
        body = {
            "model": self.cfg["model"], "stream": False, "format": schema, "keep_alive": "30m",
            "messages": [{"role": "user", "content": prompt}],
            "options": {"temperature": self.cfg["temperature"], "seed": int(seed),
                        "num_predict": self.cfg["num_predict"]},
        }
        key = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        with self.lock:
            row = self.db.execute("SELECT v FROM r WHERE k=?", (key,)).fetchone()
        if row:
            return row[0], True
        # A server failure raises: it must stop the run, not masquerade as a household decision.
        resp = requests.post(os.environ.get("FUELABM_OLLAMA_URL", self.cfg["url"]) + "/api/chat", json=body, timeout=self.cfg["timeout"])
        resp.raise_for_status()
        text = resp.json()["message"]["content"]
        with self.lock:
            self.db.execute("INSERT OR REPLACE INTO r VALUES (?,?)", (key, text))
            self.db.commit()
        return text, False

    def ask(self, prompt, schema, seed, meta):
        """Return the parsed response, or None after one retry with invalid output."""
        for attempt in range(2):
            text, was_cached = self._raw(prompt, schema, seed + 1_000_003 * attempt)
            try:
                out = json.loads(text)
                ok = all(k in out and ("enum" not in p or out[k] in p["enum"])
                         for k, p in schema["properties"].items())
            except (json.JSONDecodeError, TypeError):
                out, ok = None, False
            with self.lock:
                self.calls += 1
                self.cached += was_cached
                self.invalid += not ok
                if self.log:
                    self.log.write(json.dumps({**meta, "attempt": attempt, "seed": seed, "valid": ok,
                                               "prompt": prompt, "response": text}, ensure_ascii=False) + "\n")
            if ok:
                return out
        return None

    def close(self):
        if self.log:
            self.log.close()
        if self.db:
            self.db.close()
