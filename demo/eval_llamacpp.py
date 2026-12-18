"""Score a GGUF model on the held-out commands with llama.cpp (no Ollama in this container).

Usage: base_run.py <demo dir> <gguf path> <label> [<lora adapter gguf>]
Thinking is disabled the same way Ollama's think:false does it: an empty think block
at the start of the assistant turn.
"""
import json
import statistics
import sys
import time

demo, gguf, label = sys.argv[1:4]
lora = sys.argv[4] if len(sys.argv) > 4 else None
sys.path.insert(0, demo)
from contract import SYSTEM_PROMPT, passes  # noqa: E402
from llama_cpp import Llama  # noqa: E402

llm = Llama(model_path=gguf, n_ctx=4096, n_threads=4, seed=7, verbose=False, **({"lora_path": lora} if lora else {}))


def ask(user):
    prompt = (f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
              "<|im_start|>assistant\n<think>\n\n</think>\n\n")
    r = llm.create_completion(prompt, temperature=0.1, max_tokens=300, stop=["<|im_end|>"])
    return r["choices"][0]["text"]


rows = [json.loads(line)["messages"] for line in open(f"{demo}/seed/test.jsonl", encoding="utf-8")]
ask(rows[0][0]["content"])  # warm-up, not scored
results = []
with open(f"{demo}/results/{label}.jsonl", "w", encoding="utf-8") as f:
    for user, ref in rows:
        t = time.perf_counter()
        pred = ask(user["content"])
        secs = time.perf_counter() - t
        ok = passes(pred, ref["content"])
        results.append((ok, secs, json.loads(ref["content"])["status"]))
        f.write(json.dumps({"input": user["content"], "reference": ref["content"], "prediction": pred,
                            "pass": ok, "seconds": round(secs, 3)}, ensure_ascii=False) + "\n")
        print(("PASS " if ok else "FAIL ") + user["content"].split("\nCommand: ")[1], flush=True)

n, k = len(results), sum(r[0] for r in results)
lat = sorted(r[1] for r in results)
by = {s: f"{sum(r[0] for r in results if r[2] == s)}/{sum(1 for r in results if r[2] == s)}"
      for s in ("execute", "clarify", "unsupported")}
print(f"\n{label}: {k}/{n} right first time ({100 * k / n:.1f}%)  by status {by}  "
      f"p50 {statistics.median(lat):.2f}s  p90 {lat[int(0.9 * (n - 1))]:.2f}s")
