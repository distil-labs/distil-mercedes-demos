"""Validate the hand-written examples and write the seed dataset directory.

    python3 build_seed.py        # writes ./seed/{train,test}.jsonl, job_description.json, config.yaml
"""
import json
import pathlib
import sys

from contract import (JUDGE_INSTRUCTIONS, SYNTHGEN_INSTRUCTIONS, SYSTEM_PROMPT, build_prompt, check_docstring, facts)

HERE = pathlib.Path(__file__).parent

CONFIG = """base:
  task: question-answering
  student_model_name: Qwen3-1.7B
  teacher_model_name: zai.glm-5.3-low-thinking
evaluation:
  llm_as_a_judge_model_name: zai.glm-5.3-low-thinking
synthgen:
  train_generation_target: 3000
  mutators:
    - name: shape
      values:
        - "functions with no parameters"
        - "functions with one or two parameters and no defaults"
        - "functions with three to six parameters, some of them with defaults"
        - "methods that take self, or classmethods that take cls"
        - "async functions"
        - "functions annotated to return None"
      target_distribution: [1, 3, 4, 2, 1, 2]
    - name: errors
      values:
        - "functions that raise nothing"
        - "functions that raise exactly one exception type"
        - "functions that raise two or three different exception types"
        - "functions that raise the same exception type in two places"
      target_distribution: [3, 3, 2, 1]
tuning:
  num_train_epochs: 4
  lora_r: 64
"""


def load(name):
    pairs = []
    for block in (HERE / name).read_text(encoding="utf-8").strip("\n").split("\n=====\n"):
        source, docstring = block.split("\n-----\n")
        pairs.append((source.strip("\n"), docstring.strip("\n")))
    return pairs


def main():
    splits = {"train": load("seeds_train.txt"), "test": load("seeds_test.txt")}
    errors, seen = [], set()
    for split, pairs in splits.items():
        for i, (source, docstring) in enumerate(pairs, 1):
            name = source.split("def ")[1].split("(")[0]
            try:
                problems = check_docstring(source, docstring)
            except (ValueError, SyntaxError) as e:
                problems = [f"function rejected: {e}"]
            errors += [f"{split}[{i}] {name}: {p}" for p in problems]
            if name in seen:
                errors.append(f"{split}[{i}] {name}: duplicate function name")
            seen.add(name)
    if errors:
        sys.exit("\n".join(errors))

    seed = HERE / "seed"
    seed.mkdir(exist_ok=True)
    for split, pairs in splits.items():
        with open(seed / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for source, docstring in pairs:
                f.write(json.dumps({"messages": [{"role": "user", "content": build_prompt(source)},
                                                 {"role": "assistant", "content": docstring}]}, ensure_ascii=False) + "\n")
    (seed / "job_description.json").write_text(json.dumps(
        {"task_description": SYSTEM_PROMPT, "llm_as_a_judge_instructions": JUDGE_INSTRUCTIONS,
         "synthetic_data_generation_instructions": SYNTHGEN_INSTRUCTIONS}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    (seed / "config.yaml").write_text(CONFIG, encoding="utf-8")

    for split, pairs in splits.items():
        fs = [facts(s) for s, _ in pairs]
        print(f"{split}: {len(pairs)} functions; with defaults {sum(any(d for _, _, d in f['params']) for f in fs)}, "
              f"returning None {sum(f['returns'] is None for f in fs)}, raising {sum(bool(f['raises']) for f in fs)}, "
              f"no parameters {sum(not f['params'] for f in fs)}")
    print(f"system prompt: {len(SYSTEM_PROMPT)} chars (~{len(SYSTEM_PROMPT) // 4} tokens)")


if __name__ == "__main__":
    main()
