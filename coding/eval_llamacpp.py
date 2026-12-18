"""Score a GGUF model on the held-out functions with llama.cpp.

    python eval_llamacpp.py <gguf path> <label> [<lora adapter gguf>]

Thinking is disabled with an empty think block at the start of the assistant turn, as in training.
Writes results/<label>.jsonl with one row per function and prints the summary.
"""
import collections
import json
import pathlib
import statistics
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from contract import PREFIX, SYSTEM_PROMPT, check_docstring, clean_reply  # noqa: E402
from llama_cpp import Llama  # noqa: E402

gguf, label = sys.argv[1:3]
lora = sys.argv[3] if len(sys.argv) > 3 else None
llm = Llama(model_path=gguf, n_ctx=4096, n_threads=4, seed=7, verbose=False, **({"lora_path": lora} if lora else {}))


def ask(user):
    prompt = (f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
              "<|im_start|>assistant\n<think>\n\n</think>\n\n")
    r = llm.create_completion(prompt, temperature=0.1, max_tokens=400, stop=["<|im_end|>"])
    return r["choices"][0]["text"]


rows = [json.loads(line)["messages"] for line in open(HERE / "seed" / "test.jsonl", encoding="utf-8")]
ask(rows[0][0]["content"])  # warm-up, not scored
(HERE / "results").mkdir(exist_ok=True)
results, reasons = [], collections.Counter()
with open(HERE / "results" / f"{label}.jsonl", "w", encoding="utf-8") as f:
    for user, ref in rows:
        source = user["content"][len(PREFIX):]
        t = time.perf_counter()
        pred = ask(user["content"])
        secs = time.perf_counter() - t
        try:
            errors = check_docstring(source, clean_reply(pred))
        except (ValueError, SyntaxError) as e:
            errors = [str(e)]
        results.append((not errors, secs))
        if errors:
            reasons[errors[0].split(":")[0] if errors[0].startswith(("Args", "Returns", "Raises")) else errors[0][:40]] += 1
        f.write(json.dumps({"input": user["content"], "reference": ref["content"], "prediction": pred, "pass": not errors,
                            "errors": errors, "seconds": round(secs, 3)}, ensure_ascii=False) + "\n")
        print(("PASS " if not errors else "FAIL ") + source.split("def ")[1].split("(")[0] + ("" if not errors else "  <- " + errors[0]), flush=True)
n, k = len(results), sum(r[0] for r in results)
print(f"\n{label}: {k}/{n} follow the convention exactly ({100 * k / n:.1f}%)  median {statistics.median(r[1] for r in results):.2f}s")
print("first violation per failure:", dict(reasons.most_common()))
