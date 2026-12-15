"""Minimal client for an OpenAI-compatible server (vLLM) that returns JSON.

* Structured output: the client probes, once, which way the server enforces a
  JSON schema and uses the first that works:
    1. response_format = {"type": "json_schema", ...}   (vLLM >= 0.6, OpenAI style)
    2. structured_outputs = {"json": schema}             (vLLM >= 0.10)
    3. guided_json = schema                              (older vLLM)
    4. plain: schema in the prompt, parsed and checked   (any server)
* Deterministic: temperature 0 and a fixed seed.
* Resumable: every answer is appended to a JSONL cache keyed by item id and a
  hash of (model, system prompt, schema); re-runs skip finished items, and a
  changed prompt invalidates old answers automatically.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

MODES = ("response_format", "structured_outputs", "guided_json", "plain")
PROBE_SCHEMA = {
    "type": "object",
    "properties": {"probe_token": {"type": "string", "enum": ["pathographrag-ok"]}},
    "required": ["probe_token"],
    "additionalProperties": False,
}


class LLMError(RuntimeError):
    pass


def parse_json(text: str):
    """JSON object from model text, tolerating code fences and leading prose."""
    if text is None:
        raise ValueError("empty response")
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    try:
        return json.loads(t)
    except json.JSONDecodeError as original:
        start = t.find("{")
        end = t.rfind("}")
        candidate = t[start:end + 1] if start >= 0 and end > start else (t[start:] if start >= 0 else "")
        if not candidate:
            raise original
        candidate = re.sub(r",\s*([}\]])", r"\1", candidate)
        candidate = re.sub(r"\\(?![\"\\/bfnrtu])", r"\\\\", candidate)

        stack = []
        quoted = False
        escaped = False
        for char in candidate:
            if escaped:
                escaped = False
                continue
            if char == "\\" and quoted:
                escaped = True
            elif char == '"':
                quoted = not quoted
            elif not quoted:
                if char in "{[":
                    stack.append("}" if char == "{" else "]")
                elif char in "}]":
                    if stack and stack[-1] == char:
                        stack.pop()
        if not quoted:
            candidate = candidate.rstrip().rstrip(",")
            while stack:
                candidate += stack.pop()
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            raise original


def check_required(obj, schema) -> None:
    """Validate the JSON schema features used by the extraction and answer schemas."""
    alternatives = schema.get("anyOf")
    if alternatives is not None:
        errors = []
        for alternative in alternatives:
            try:
                check_required(obj, alternative)
                break
            except ValueError as exc:
                errors.append(str(exc))
        else:
            raise ValueError(f"value does not match any allowed schema: {'; '.join(errors)}")
        return

    schema_type = schema.get("type")
    if schema_type == "object":
        if not isinstance(obj, dict):
            raise ValueError("expected an object")
        for k in schema.get("required", []):
            if k not in obj:
                raise ValueError(f"missing key {k}")
        properties = schema.get("properties", {})
        if schema.get("additionalProperties") is False:
            extra = set(obj) - set(properties)
            if extra:
                raise ValueError(f"unexpected properties: {', '.join(sorted(extra))}")
        for k, sub in properties.items():
            if k in obj:
                check_required(obj[k], sub)
    elif schema_type == "array":
        if not isinstance(obj, list):
            raise ValueError("expected an array")
        if "items" in schema:
            for item in obj:
                check_required(item, schema["items"])
    elif schema_type == "string" and not isinstance(obj, str):
        raise ValueError("expected a string")
    elif schema_type == "boolean" and not isinstance(obj, bool):
        raise ValueError("expected a boolean")
    elif schema_type == "integer" and (not isinstance(obj, int) or isinstance(obj, bool)):
        raise ValueError("expected an integer")
    elif schema_type == "number" and (
        not isinstance(obj, (int, float)) or isinstance(obj, bool)
    ):
        raise ValueError("expected a number")
    elif schema_type == "null" and obj is not None:
        raise ValueError("expected null")

    if "enum" in schema and obj not in schema["enum"]:
        raise ValueError(f"value must be one of {schema['enum']}")


def repair_required(obj, schema) -> dict:
    """Fill only missing top-level fields when the model truncated a JSON object.

    Missing array fields become empty lists and nullable fields become null. This avoids
    inventing clinical facts while allowing a partial response to be validated.
    """
    if not isinstance(obj, dict) or schema.get("type") != "object":
        return obj
    repaired = dict(obj)
    properties = schema.get("properties", {})
    for key in schema.get("required", []):
        if key not in repaired:
            sub = properties.get(key, {})
            if sub.get("type") == "array":
                repaired[key] = []
            elif sub.get("anyOf"):
                repaired[key] = None
            elif sub.get("type") == "string":
                repaired[key] = ""
            elif sub.get("type") == "boolean":
                repaired[key] = None
            elif sub.get("type") in ("integer", "number"):
                repaired[key] = None
    return repaired


def context_overflow(message: str) -> tuple[int, int] | None:
    """(context limit, prompt tokens) from a vLLM 'maximum context length' error, else None."""
    lim = re.search(r"maximum context length is (\d+)", message)
    used = re.search(r"(\d+) (?:tokens )?in the messages|has (\d+) input tokens|(\d+) input tokens", message)
    if not (lim and used):
        return None
    return int(lim.group(1)), int(next(g for g in used.groups() if g))


class TruncatedOutput(ValueError):
    """A probe answer that was cut off at the token limit: says nothing about whether the mode works."""


class LLMClient:
    def __init__(self, base_url: str = "http://localhost:8000/v1", model: str = "Qwen/Qwen2.5-14B-Instruct",
                 api_key: str = "EMPTY", timeout: float = 300, max_retries: int = 4, seed: int = 0,
                 mode: str | None = None):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        self.timeout, self.max_retries, self.seed = timeout, max_retries, seed
        self.mode = mode
        self._forced = mode is not None
        self._schema_modes: dict[str, str] = {}
        self.mode_notes: dict[str, list[str]] = {}
        self._max_len: int | None = None
        self._local = threading.local()

    # -- transport ---------------------------------------------------------------
    def _session(self):
        if not hasattr(self._local, "s"):
            self._local.s = requests.Session()
        return self._local.s

    def _body(self, system: str, user: str, schema: dict, max_tokens: int, mode: str) -> dict:
        if mode == "plain":
            system = (system + "\n\nReturn only one JSON object that matches this JSON schema, with no other text:\n"
                      + json.dumps(schema))
        body = {"model": self.model, "temperature": 0, "seed": self.seed, "max_tokens": max_tokens,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if mode == "response_format":
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "extraction", "schema": schema, "strict": True}}
        elif mode == "structured_outputs":
            body["structured_outputs"] = {"json": schema}
        elif mode == "guided_json":
            body["guided_json"] = schema
        return body

    def _post(self, body: dict) -> dict:
        url = f"{self.base_url}/chat/completions"
        delay = 2.0
        for attempt in range(self.max_retries + 1):
            try:
                r = self._session().post(url, headers=self.headers, json=body, timeout=self.timeout)
            except requests.RequestException as exc:
                if attempt == self.max_retries:
                    raise LLMError(f"request failed: {exc}") from exc
            else:
                if r.status_code == 200:
                    return r.json()
                if 400 <= r.status_code < 500 and r.status_code != 429:
                    raise LLMError(f"HTTP {r.status_code}: {r.text[:300]}")
                if attempt == self.max_retries:
                    raise LLMError(f"HTTP {r.status_code} after retries: {r.text[:300]}")
            time.sleep(delay)
            delay = min(delay * 2, 30)
        raise LLMError("unreachable")

    def _post_fitted(self, body: dict) -> dict:
        """_post, and if the prompt estimate was short and the server says the context is exceeded,
        retry once with max_tokens set from the server's own token count."""
        try:
            return self._post(body)
        except LLMError as exc:
            over = context_overflow(str(exc))
            if not over or over[0] - over[1] - 16 < 128:
                raise
            body["max_tokens"] = over[0] - over[1] - 16
            return self._post(body)

    # -- structured calls ----------------------------------------------------------
    def _probe(self, mode: str, schema: dict | None, system: str | None = None, user: str | None = None,
               max_tokens: int = 1500) -> None:
        """Raise unless the server enforces the schema in this mode.

        Without a schema: a tiny probe schema. With one: the real task (its system prompt and a real item),
        so a mode is only rejected for a real reason, never because a toy prompt ran out of tokens.
        """
        if schema is None:
            body = self._body("You are a helpful assistant.", "Say hello in one short sentence.", PROBE_SCHEMA, 40,
                              mode)
        else:
            body = self._budget(self._body(system or "You are a helpful assistant.",
                                           user or "Say hello in one short sentence.", schema, max_tokens, mode))
        resp = self._post_fitted(body)
        choice = resp["choices"][0]
        content = choice["message"]["content"]
        try:
            obj = parse_json(content)
            if schema is None:
                if obj.get("probe_token") != "pathographrag-ok":
                    raise ValueError("schema not enforced")
            else:
                check_required(obj, schema)
        except (ValueError, json.JSONDecodeError) as exc:
            snippet = re.sub(r"\s+", " ", str(content or ""))[:80]
            msg = f"{exc} (finish_reason={choice.get('finish_reason')}, output starts: {snippet!r})"
            if schema is not None and choice.get("finish_reason") == "length" and str(content or "").lstrip()[:1] == "{":
                raise TruncatedOutput(msg)
            raise ValueError(msg)

    def detect_mode(self, schema: dict | None = None, system: str | None = None, user: str | None = None,
                    max_tokens: int = 1500) -> str:
        """First structured-output mode the server honours; with a schema, one that also handles that task.
        Reasons for skipped modes are kept in self.mode_notes."""
        if self._forced:
            return self.mode
        if self.mode is None:
            notes = []
            for mode in MODES:
                try:
                    self._probe(mode, None)
                    self.mode = mode
                    break
                except (LLMError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                    notes.append(f"{mode}: {str(exc)[:200]}")
            else:
                raise LLMError("No structured-output mode worked:\n  " + "\n  ".join(notes))
            self.mode_notes["probe"] = notes
        if schema is None:
            return self.mode
        key = json.dumps(schema, sort_keys=True)
        if key not in self._schema_modes:
            notes = []
            for mode in [self.mode] + [m for m in MODES if m != self.mode]:
                try:
                    self._probe(mode, schema, system, user, max_tokens)
                    self._schema_modes[key] = mode
                    break
                except TruncatedOutput:
                    # The server was writing schema-shaped JSON and ran out of tokens on this (long) item:
                    # the mode works; the item itself is handled, with more tokens, by chat_json.
                    self._schema_modes[key] = mode
                    break
                except (LLMError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                    notes.append(f"{mode}: {str(exc)[:200]}")
            else:
                raise LLMError("No structured-output mode handled the task schema:\n  " + "\n  ".join(notes))
            self.mode_notes[key] = notes
        return self._schema_modes[key]

    def skipped_modes(self, schema: dict) -> list[str]:
        return self.mode_notes.get(json.dumps(schema, sort_keys=True), [])

    def use_mode(self, schema: dict, mode: str) -> None:
        """Use this mode for the schema without probing (e.g. the mode the cached answers were made with)."""
        if not self._forced and mode in MODES:
            self._schema_modes[json.dumps(schema, sort_keys=True)] = mode
            if self.mode is None:
                self.mode = mode

    def known_mode(self, schema: dict) -> str | None:
        """Mode already chosen for this schema (None if nothing was run with it)."""
        if self._forced:
            return self.mode
        return self._schema_modes.get(json.dumps(schema, sort_keys=True))

    def context_length(self) -> int | None:
        """max_model_len reported by the server (vLLM), cached."""
        if self._max_len is None:
            self._max_len = 0                 # asked once; 0 means the server did not say
            try:
                r = self._session().get(f"{self.base_url}/models", headers=self.headers, timeout=10)
                for m in r.json().get("data", []):
                    if m.get("id") == self.model or len(r.json().get("data", [])) == 1:
                        self._max_len = int(m.get("max_model_len") or 0) or 0
            except Exception:
                self._max_len = 0
        return self._max_len or None

    def _budget(self, body: dict) -> dict:
        """Cap max_tokens so prompt + answer fit the context window (prompt estimated at 3 characters/token)."""
        limit = self.context_length()
        if limit:
            prompt_chars = sum(len(m["content"]) for m in body["messages"])
            room = limit - prompt_chars // 3 - 64
            body["max_tokens"] = max(128, min(body["max_tokens"], room))
        return body

    def chat_json(self, system: str, user: str, schema: dict, max_tokens: int = 1024) -> dict:
        mode = self.detect_mode(schema, system, user, max_tokens)
        tokens = max_tokens
        last_err = None
        for _ in range(3):
            body = self._budget(self._body(system, user, schema, tokens, mode))
            resp = self._post_fitted(body)
            choice = resp["choices"][0]
            try:
                if choice.get("finish_reason") == "length":
                    raise ValueError("response truncated")
                obj = parse_json(choice["message"]["content"])
                obj = repair_required(obj, schema)
                check_required(obj, schema)
                return obj
            except (ValueError, json.JSONDecodeError) as exc:
                last_err = f"{exc} (finish_reason={choice.get('finish_reason')})"
                if choice.get("finish_reason") == "length":
                    if body["max_tokens"] < tokens:
                        break             # no more room in the context window
                    tokens *= 2           # answer was cut off: allow more room
        raise LLMError(f"no valid JSON after retries: {last_err}")

    def server_version(self) -> str | None:
        try:
            r = self._session().get(self.base_url.rsplit("/v1", 1)[0] + "/version", timeout=10)
            return r.json().get("version") if r.status_code == 200 else None
        except Exception:
            return None


# ---------------------------------------------------------------------------
# Resumable batch runner
# ---------------------------------------------------------------------------
def prompt_version(model: str, system: str, schema: dict) -> str:
    return hashlib.sha1((model + "\n" + system + "\n" + json.dumps(schema, sort_keys=True)).encode()).hexdigest()[:12]


class JsonlCache:
    def __init__(self, path: Path, version: str):
        self.path, self.version = Path(path), version
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.done: dict[str, dict] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue          # a line cut off by an interrupted run
                if rec.get("version") == version:
                    self.done[rec["key"]] = rec
        self._lock = threading.Lock()
        self._fh = open(self.path, "a", encoding="utf-8")

    def add(self, key: str, output=None, error: str | None = None, mode: str | None = None,
            input_hash: str | None = None) -> dict:
        rec = {"key": key, "version": self.version, "input_hash": input_hash,
               "output": output, "error": error, "mode": mode}
        with self._lock:
            self._fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self._fh.flush()
            self.done[key] = rec
        return rec

    def close(self):
        self._fh.close()


def run_batch(client: LLMClient, items: list[tuple[str, str]], system: str, schema: dict, cache_path: Path,
              max_tokens: int = 1024, concurrency: int = 32, retry_errors: bool = True, label: str = "items",
              rerun_other_modes: bool = True) -> dict:
    """items: (key, user_prompt). Returns {key: record}; finished keys are read from the cache.

    With rerun_other_modes, cached answers made with a different structured-output mode than the one
    chosen now (or with no mode recorded, i.e. by an older version) are run again, so a run never mixes
    schema-enforced and unenforced answers. When every cached answer has the same mode and nothing is
    left to run, no request is sent at all.
    """
    cache = JsonlCache(cache_path, prompt_version(client.model, system, schema))
    if len({key for key, _ in items}) != len(items):
        cache.close()
        raise ValueError("run_batch item keys must be unique")
    input_hashes = {
        key: hashlib.sha256(json.dumps([user, max_tokens, client.seed], ensure_ascii=False).encode()).hexdigest()
        for key, user in items
    }

    def cache_is_current(key):
        return key in cache.done and cache.done[key].get("input_hash") == input_hashes[key]

    todo = [(k, u) for k, u in items
            if not cache_is_current(k) or (retry_errors and cache.done[k].get("error"))]
    ok = [k for k, _ in items if cache_is_current(k) and not cache.done[k].get("error")]
    stored = {cache.done[k].get("mode") for k in ok}
    if len(stored) == 1 and None not in stored and todo:
        client.use_mode(schema, next(iter(stored)))     # resuming: keep the mode of the answers so far
    mode = None
    if todo or (rerun_other_modes and (len(stored) > 1 or None in stored)):
        mode = client.detect_mode(schema, system, (todo or items)[0][1], max_tokens)
        stale = {k for k in ok if cache.done[k].get("mode") != mode} if rerun_other_modes else set()
        if stale:
            print(f"  {label}: {len(stale):,} cached answers were made without {mode}; running them again")
            todo += [(k, u) for k, u in items if k in stale]
    print(f"  {label}: {len(items) - len(todo):,} cached, {len(todo):,} to run")
    t0, n = time.time(), 0
    if todo:
        print(f"  {label}: structured output via {mode}")
        for note in client.skipped_modes(schema):
            print(f"    skipped {note}")

        def work(key, user):
            try:
                return cache.add(key, output=client.chat_json(system, user, schema, max_tokens), mode=mode,
                                 input_hash=input_hashes[key])
            except Exception as exc:  # keep going; failures are recorded and retried next run
                return cache.add(key, error=f"{type(exc).__name__}: {str(exc)[:300]}", mode=mode,
                                 input_hash=input_hashes[key])

        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = [pool.submit(work, k, u) for k, u in todo]
            for f in as_completed(futures):
                f.result()
                n += 1
                if n % 50 == 0 or n == len(todo):
                    rate = n / max(time.time() - t0, 1e-6)
                    eta = (len(todo) - n) / max(rate, 1e-6)
                    print(f"\r  {label}: {n:,}/{len(todo):,} ({rate:.1f}/s, ~{eta / 60:.0f} min left)",
                          end="", flush=True)
        print()
    out = {k: cache.done[k] for k, _ in items if cache_is_current(k)}
    cache.close()
    return out
