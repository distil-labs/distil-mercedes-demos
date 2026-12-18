"""Run the held-out commands through a model and score them with the contract.

    python3 eval.py --ollama qwen3:1.7b                   # local model through Ollama
    python3 eval.py --api <model> --base-url <url>        # any OpenAI-compatible API, key in $EVAL_API_KEY
    python3 eval.py --distil <endpoint-name>              # a distil labs hosted endpoint, key in $EVAL_API_KEY

Prompts come from seed/test.jsonl, so they are identical to the training format.
One unscored warm-up call runs first so model load time is not counted as latency.
Writes results/<label>.jsonl (one row per command) and prints the summary line.
"""
import argparse
import json
import os
import pathlib
import statistics
import time
import urllib.request

from contract import SYSTEM_PROMPT, passes

HERE = pathlib.Path(__file__).parent


def post(url, body, headers=None):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json", **(headers or {})})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())


def ask_ollama(model, user, host):
    r = post(f"{host}/api/chat", {
        "model": model, "stream": False, "think": False,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}],
        "options": {"temperature": 0.1, "num_predict": 300}})
    return r["message"]["content"]


def ask_api(model, user, base_url):
    r = post(f"{base_url.rstrip('/')}/chat/completions", {
        "model": model, "temperature": 0.1, "max_tokens": 300,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]},
        {"Authorization": f"Bearer {os.environ['EVAL_API_KEY']}"})
    return r["choices"][0]["message"]["content"]


def ask_distil(endpoint, user):
    """A distil labs inference endpoint, with the sampling and thinking settings from the model's own client."""
    r = post("https://inference.distillabs.ai/v1/chat/completions", {
        "model": endpoint, "temperature": 0.7, "top_p": 0.8, "top_k": 20, "max_tokens": 300,
        "response_format": {"type": "json_object"}, "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]},
        {"Authorization": f"Bearer {os.environ['EVAL_API_KEY']}"})
    return r["choices"][0]["message"]["content"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ollama", metavar="MODEL")
    p.add_argument("--host", default="http://localhost:11434")
    p.add_argument("--api", metavar="MODEL")
    p.add_argument("--base-url")
    p.add_argument("--distil", metavar="ENDPOINT")
    p.add_argument("--label", help="name for the results file (defaults to the model name)")
    a = p.parse_args()
    if sum(map(bool, (a.ollama, a.api, a.distil))) != 1:
        p.error("pass exactly one of --ollama, --api or --distil")
    model = a.ollama or a.api or a.distil
    if a.ollama:
        ask = lambda u: ask_ollama(model, u, a.host)  # noqa: E731
    elif a.api:
        ask = lambda u: ask_api(model, u, a.base_url)  # noqa: E731
    else:
        ask = lambda u: ask_distil(model, u)  # noqa: E731

    rows = [json.loads(line)["messages"] for line in open(HERE / "seed" / "test.jsonl", encoding="utf-8")]
    for _ in range(4):  # warm-up, not scored; a hosted model can time out on its first call while it loads
        try:
            ask(rows[0][0]["content"])
            break
        except Exception:
            time.sleep(10)

    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    label = a.label or model.replace("/", "_").replace(":", "-")
    results = []
    with open(out_dir / f"{label}.jsonl", "w", encoding="utf-8") as f:
        for user, ref in rows:
            t = time.perf_counter()
            try:
                pred = ask(user["content"])
            except Exception as e:  # a failed call is a failed command, keep going
                pred = f"ERROR: {e}"
            secs = time.perf_counter() - t
            ok = passes(pred, ref["content"])
            results.append((ok, secs, json.loads(ref["content"])["status"]))
            f.write(json.dumps({"input": user["content"], "reference": ref["content"], "prediction": pred,
                                "pass": ok, "seconds": round(secs, 3)}, ensure_ascii=False) + "\n")
            print(("PASS " if ok else "FAIL ") + user["content"].split("\nCommand: ")[1])

    n, k = len(results), sum(r[0] for r in results)
    lat = sorted(r[1] for r in results)
    by = {s: f"{sum(r[0] for r in results if r[2] == s)}/{sum(1 for r in results if r[2] == s)}"
          for s in ("execute", "clarify", "unsupported")}
    print(f"\n{label}: {k}/{n} right first time ({100 * k / n:.1f}%)  by status {by}  "
          f"p50 {statistics.median(lat):.2f}s  p90 {lat[int(0.9 * (n - 1))]:.2f}s")


if __name__ == "__main__":
    main()
