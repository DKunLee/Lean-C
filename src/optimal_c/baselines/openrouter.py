"""One explicitly routed M4 comparator. Persist each potentially billable attempt."""

import json
import math
import os
import time
import urllib.error
import urllib.request
import uuid
from decimal import Decimal

from optimal_c.teacher.backends import _extract_message_content
from optimal_c.teacher.prompts import build_teacher_messages

from .storage import Incompatible, Journal, fingerprint, freeze_json, read_json, save

MODEL = "qwen/qwen3-coder-flash"
ROOT = "https://openrouter.ai/api/v1/"
CAP = Decimal("2.75")


class ProviderError(RuntimeError):
    pass


class Rejected(ProviderError):
    """Definitive rejection, no completion was delivered."""


def request(route, payload=None):
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise Rejected("Missing OPENROUTER_API_KEY")
    req = urllib.request.Request(
        ROOT + route,
        data=json.dumps(payload).encode() if payload else None,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=120 if payload else 20) as response:
                result = json.load(response)
        except urllib.error.HTTPError as exc:
            code = exc.code
            if attempt < 2 and (code == 429 or (not payload and code in (500, 502, 503, 504))):
                print(f"OpenRouter HTTP {code}, backing off", flush=True)
                time.sleep(5 * (attempt + 1))
                continue
            error = Rejected if 400 <= code < 500 and code != 408 else ProviderError
            raise error(f"OpenRouter HTTP {code} ({route})") from None
        except (OSError, urllib.error.URLError):
            if not payload and attempt < 2:
                time.sleep(2**attempt)
                continue
            raise ProviderError(f"Network failure on {route}. No blind POST retries.") from None
        if not isinstance(result, dict):
            raise ProviderError("Invalid OpenRouter envelope")
        if "error" in result:
            err = result["error"]
            code = err.get("code") if isinstance(err, dict) else None
            error = Rejected if code in (400, 401, 402, 403, 404, 429) else ProviderError
            raise error(f"OpenRouter returned an error (code {code!r})")
        return result


def check_account():
    meta = request("key")["data"]
    limit, remaining = meta.get("limit"), meta.get("limit_remaining")
    if limit is None or remaining is None or not 0 < Decimal(str(limit)) <= CAP:
        raise Rejected("Use a dedicated OpenRouter key capped at $2.75 or less")
    if not 0 < Decimal(str(remaining)) <= CAP:
        raise Rejected("Dedicated key exhausted or invalid remaining budget")
    info = request(f"models/{MODEL}/endpoints")["data"]
    endpoint = next((item for item in info["endpoints"] if item["tag"] == "alibaba"), None)
    if (
        info["id"] != MODEL
        or not endpoint
        or not {"temperature", "top_p", "max_tokens"} <= set(endpoint["supported_parameters"])
    ):
        raise Rejected(f"{MODEL} on Alibaba unavailable or incompatible")
    return Decimal(str(remaining)), endpoint["pricing"]


def parse_response(result):
    if result.get("model") != MODEL or str(result.get("provider", "")).lower() != "alibaba":
        raise ProviderError("Unexpected model or upstream provider")
    choices = result.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise ProviderError("Malformed choices")
    choice = choices[0]
    msg = choice.get("message")
    if choice.get("error") or choice.get("finish_reason") == "error" or not isinstance(msg, dict):
        raise ProviderError("Missing or failed assistant message")
    if (
        "content" not in msg
        and not msg.get("refusal")
        and choice.get("finish_reason") != "content_filter"
    ):
        raise ProviderError("Malformed assistant message")
    content = msg.get("content")
    if content is not None and not isinstance(content, (str, list)):
        raise ProviderError("Malformed assistant content")
    if isinstance(content, list) and any(
        not isinstance(p, str) and not (isinstance(p, dict) and isinstance(p.get("text"), str))
        for p in content
    ):
        raise ProviderError("Malformed content block")
    text = _extract_message_content(content)
    return text if text.strip() else ""


def usage_summary(rows):
    return {
        "saved": len(rows),
        "prompt_tokens": sum(r["prompt_tokens"] for r in rows),
        "completion_tokens": sum(r["completion_tokens"] for r in rows),
        "cost_usd": str(sum(Decimal(r["cost_usd"]) for r in rows)),
        "estimated_requests": sum(r["estimated"] for r in rows),
    }


class Client:
    def __init__(self, folder, binding):
        self.folder = folder
        self.journal = Journal(folder / "requests.jsonl", binding)
        self.intent = folder / "inflight.json"
        self.remaining = None

    def complete(self, index, program, rank, messages, temp, top_p, tokens):
        payload = {
            "model": MODEL,
            "messages": messages,
            "temperature": temp,
            "top_p": top_p,
            "max_tokens": tokens,
            "provider": {"only": ["alibaba"], "allow_fallbacks": False},
        }
        tag = {"index": index, "program_id": program, "rank": rank, "payload": fingerprint(payload)}
        rows = self.journal.rows
        if index < len(rows):
            if rows[index]["tag"] != tag:
                raise Incompatible("Different OpenRouter prompt, order or parameters")
            return rows[index]["text"]
        if index != len(rows):
            raise Incompatible("Missing saved OpenRouter requests")
        if self.intent.exists():
            pending = read_json(self.intent)
            if pending["state"] == "sent" and pending["tag"]["index"] >= index:
                if pending["tag"] != tag or os.environ.get("M4_RETRY_REQUEST") != pending["retry_id"]:
                    raise ProviderError(
                        f"Request {index} possibly billed. Review usage before authorizing replay."
                    )
                print(f"Explicitly replaying uncertain request {index}", flush=True)
        if self.remaining is None:
            self.remaining, self.prices = check_account()
            freeze_json(self.folder / "pricing.json", self.prices)
            spent = Decimal(usage_summary(rows)["cost_usd"])
            probe_path = self.folder / "probe" / "probe.json"
            if probe_path.exists():
                spent += Decimal(read_json(probe_path)["cost_usd"])
            self.remaining = min(self.remaining, CAP - spent)
        # Byte estimate plus template allowance. The provider key is the hard ceiling.
        prompt_bound = len(json.dumps(messages, ensure_ascii=False).encode()) + 512
        prices = self.prices
        for tier in prices.get("overrides", []):
            if prompt_bound >= tier["min_prompt_tokens"]:
                prices = tier
        ceiling = Decimal(prices["prompt"]) * prompt_bound + Decimal(prices["completion"]) * tokens
        if ceiling > self.remaining:
            raise Rejected(f"Insufficient remaining budget for request {index}")
        # A replay authorization applies once, even if another timeout occurs
        # on the same rank or the notebook restarts with its settings unchanged.
        save(self.intent, {"state": "sent", "tag": tag, "retry_id": uuid.uuid4().hex})
        try:
            response = request("chat/completions", payload)
        except Rejected:
            save(self.intent, {"state": "rejected", "tag": tag})
            raise
        text = parse_response(response)
        usage = response.get("usage") or {}
        cost = Decimal(str(usage["cost"])) if usage.get("cost") is not None else ceiling
        if not math.isfinite(cost) or cost < 0:
            raise ProviderError("Invalid usage accounting")
        row = {
            "tag": tag,
            "text": text,
            "model": MODEL,
            "provider": "Alibaba",
            "id": response.get("id"),
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "cost_usd": str(cost),
            "estimated": usage.get("cost") is None,
        }
        self.journal.append(row)
        self.remaining -= cost
        if len(rows) % 25 == 0 or index == 0:
            print(f"OpenRouter usage {usage_summary(rows)}", flush=True)
        return text


def probe(folder, binding):
    folder.mkdir(parents=True, exist_ok=True)
    client = Client(folder, binding)
    if (folder / "probe.json").exists() and len(client.journal.rows) != 1:
        raise Incompatible("Missing probe ledger")
    text = client.complete(
        0, "compatibility", 0, [{"role": "user", "content": "Reply with OK."}], 0, 1, 16
    )
    if not text.strip():
        raise ProviderError("Empty compatibility response")
    freeze_json(folder / "probe.json", usage_summary(client.journal.rows))


def generate(folder, binding, records, options, completed):
    client = Client(folder, binding)
    if not completed * options["k"] <= len(client.journal.rows) <= len(records) * options["k"]:
        raise Incompatible("Request ledger mismatch. Refusing to repeat completed calls.")
    for i, rec in enumerate(records):
        messages = build_teacher_messages(rec, options["prompt_version"])
        texts = []
        for rank in range(options["k"]):
            text = client.complete(
                i * options["k"] + rank,
                rec.program_id,
                rank + 1,
                messages,
                options["temperature"] if rank else 0,
                options["top_p"] if rank else 1,
                options["max_new_tokens"],
            )
            texts.append(text)
        yield texts
