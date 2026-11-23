"""Finds out why a run gets 503 from the API.

1. Lists every model call of every run: role, prompt length, ok or failed.
2. Sends the formula prompt of a run again, rebuilt exactly as the loop built
   it: to Qwen streamed, and to the other two models (gpt-oss also with
   reasoning effort low). Shows how long each answer takes and whether it is
   usable.

Run in the container: python3 /work/aesat/diag_503.py [run folder]
Without a folder it uses the newest run.
"""
import json
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import heureka_optimization_main as h
from population import Candidate

runs = sorted(h.RESULTS.glob("run_*"))

# 1. all model calls, to see which role and which prompt sizes fail
print("== model calls per run (role, prompt chars, ok)")
for run in runs:
    log = run / "progress.jsonl"
    if not log.exists():
        continue
    calls = [json.loads(l) for l in log.open() if '"llm_call"' in l]
    failed = [c for c in calls if not c.get("ok")]
    if not failed:
        continue
    print(f"{run.name}: {len(calls)} calls, {len(failed)} failed")
    for c in calls[-6:]:
        print(f"   {c['role']:<10} {c.get('prompt_chars', '?'):>6}  "
              f"{'ok' if c.get('ok') else 'FAILED'}  {c['seconds']}s")

# 2. the formula prompt of the run, rebuilt from its own files
run = Path(sys.argv[1]) if len(sys.argv) > 1 else runs[-1]
ideas = [json.loads(l) for l in (run / "progress.jsonl").open() if '"event": "idea"' in l]
if not ideas:
    sys.exit(f"{run.name} has no idea yet")
idea = ideas[-1]["idea"]
tried = [Candidate(**c) for c in json.loads((run / "generation_000.json").read_text())["candidates"]]
best = max((c for c in tried if c.score is not None), key=lambda c: c.score)
template = (run / "language.txt").read_text() + "\n\n" + (run / "formula_min.txt").read_text()
full = template.format(idea=f"{idea.strip()}\n\n{h.format_references(tried, best)}")

url = f"{h.Config.DEEPSEEK_API_BASE}/chat/completions"
headers = {"Authorization": f"Bearer {h.Config.DEEPSEEK_API_KEY}"}
model = h.Config.DEEPSEEK_MODEL


def send(name, text, repeats=2, **extra):
    """The same request `repeats` times. Per attempt: status, seconds, why the
    answer ended (finish_reason: stop or length), output tokens, length of
    reasoning and answer, and whether the answer holds an EXPRESSION: line."""
    print(f"{name}  ({len(text)} chars, extra {extra or 'none'})", flush=True)
    for _ in range(repeats):
        start = time.time()
        try:
            r = requests.post(url, headers=headers, timeout=800, json={
                "model": model, "messages": [{"role": "user", "content": text}], **extra})
        except requests.RequestException as e:
            print(f"   {type(e).__name__} after {time.time() - start:.0f}s", flush=True)
            continue
        took = time.time() - start
        if r.status_code != 200:
            print(f"   {r.status_code} after {took:.0f}s  {r.text[:150]}", flush=True)
            continue
        body = r.json()
        choice = body["choices"][0]
        message = choice["message"]
        content = message.get("content") or ""
        reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
        tokens = (body.get("usage") or {}).get("completion_tokens")
        print(f"   200 after {took:.0f}s  finish_reason {choice.get('finish_reason')}  "
              f"output tokens {tokens}  reasoning {len(reasoning)} chars  "
              f"answer {len(content)} chars  EXPRESSION {'yes' if 'EXPRESSION:' in content else 'NO'}",
              flush=True)


def send_stream(name, text, repeats=2, **extra):
    """Like send, but streamed: the answer arrives piece by piece, so the
    connection is never idle. Shows whether the 10-minute cut-off also applies
    to a connection that keeps receiving data."""
    print(f"{name}  ({len(text)} chars, streamed, extra {extra or 'none'})", flush=True)
    for _ in range(repeats):
        start = time.time()
        content, reasoning, finish = [], [], None
        try:
            with requests.post(url, headers=headers, stream=True, timeout=(30, 300), json={
                    "model": model, "stream": True,
                    "messages": [{"role": "user", "content": text}], **extra}) as r:
                if r.status_code != 200:
                    print(f"   {r.status_code} after {time.time() - start:.0f}s  {r.text[:150]}",
                          flush=True)
                    continue
                for line in r.iter_lines(decode_unicode=True):
                    if not line or not line.startswith("data:"):
                        continue
                    data = line[len("data:"):].strip()
                    if data == "[DONE]":
                        break
                    choice = (json.loads(data).get("choices") or [{}])[0]
                    delta = choice.get("delta") or {}
                    content.append(delta.get("content") or "")
                    reasoning.append(delta.get("reasoning_content") or delta.get("reasoning") or "")
                    finish = choice.get("finish_reason") or finish
        except requests.RequestException as e:
            print(f"   {type(e).__name__} after {time.time() - start:.0f}s", flush=True)
            continue
        answer = "".join(content)
        print(f"   200 after {time.time() - start:.0f}s  finish_reason {finish}  "
              f"reasoning {len(''.join(reasoning))} chars  answer {len(answer)} chars  "
              f"EXPRESSION {'yes' if 'EXPRESSION:' in answer else 'NO'}", flush=True)


print(f"\n== formula prompt of {run.name}")
# Qwen streamed: does streaming avoid the cut-off after 600 s?
send_stream(f"{model}", full)
# the other two models on the same prompt: how long, and is the answer usable?
# each model with its own base and key from config.py, as in the main
for prefix in ("CLAUDE", "OPENAI"):
    url = f"{getattr(h.Config, prefix + '_API_BASE')}/chat/completions"
    headers = {"Authorization": f"Bearer {getattr(h.Config, prefix + '_API_KEY')}"}
    model = getattr(h.Config, prefix + "_MODEL")
    send(model, full)
# gpt-oss is the model most likely to honour reasoning_effort
send(f"{model}, reasoning_effort low", full, reasoning_effort="low")
