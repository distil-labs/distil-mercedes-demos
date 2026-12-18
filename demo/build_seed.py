"""Validate the hand-written rows and write the seed dataset directory.

    python3 build_seed.py        # writes ./seed/{train,test}.jsonl, job_description.json, config.yaml
"""
import collections
import json
import pathlib
import sys

from contract import (FUNCTIONS, JUDGE_INSTRUCTIONS, SEATS, SYNTHGEN_INSTRUCTIONS, SYSTEM_PROMPT, build_prompt,
                      check_output, dump)
from seeds import TEST, TRAIN

CONFIG = """base:
  task: question-answering
  student_model_name: Qwen3-1.7B
  teacher_model_name: zai.glm-5.3-low-thinking
evaluation:
  llm_as_a_judge_model_name: zai.glm-5.3-low-thinking
synthgen:
  output_is_json: true
  train_generation_target: 4000
  mutators:
    - name: outcome
      values:
        - "commands with one clear request that becomes one function call"
        - "commands with two or three requests that execute in the order spoken"
        - "commands where the function is unclear under rule 5, answered with clarify and ask function"
        - "commands where a required value is missing or outside its allowed values, answered with clarify"
        - "commands that match no catalog function, answered with unsupported"
        - "commands that need rule 1, 2, 3, 4 or 7 to resolve: zone words, level words, relative requests, stated needs or corrections"
      target_distribution: [4, 2, 1, 2, 1, 3]
    - name: domain
      values:
        - "about climate functions"
        - "about seat functions"
        - "about lighting functions"
        - "about windows, roof, trunk and locks"
        - "about media functions"
        - "about navigation functions"
        - "about phone functions"
        - "about vehicle and display functions"
tuning:
  num_train_epochs: 4
  lora_r: 64
"""


def main():
    errors, seen = [], {}
    for split, rows in (("train", TRAIN), ("test", TEST)):
        for i, (seat, command, out) in enumerate(rows, 1):
            where = f"{split}[{i}] {command!r}"
            if seat not in SEATS:
                errors.append(f"{where}: bad speaker seat")
            errors += [f"{where}: {e}" for e in check_output(out, command)]
            key = " ".join(command.lower().split()).rstrip(".?!")
            if key in seen:
                errors.append(f"{where}: duplicate of {seen[key]}")
            seen[key] = where
    if errors:
        sys.exit("\n".join(errors))

    seed = pathlib.Path(__file__).parent / "seed"
    seed.mkdir(exist_ok=True)
    for split, rows in (("train", TRAIN), ("test", TEST)):
        with open(seed / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for seat, command, out in rows:
                row = {"messages": [{"role": "user", "content": build_prompt(seat, command)},
                                    {"role": "assistant", "content": dump(out)}]}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    (seed / "job_description.json").write_text(json.dumps(
        {"task_description": SYSTEM_PROMPT, "llm_as_a_judge_instructions": JUDGE_INSTRUCTIONS,
         "synthetic_data_generation_instructions": SYNTHGEN_INSTRUCTIONS},
        indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (seed / "config.yaml").write_text(CONFIG, encoding="utf-8")

    for split, rows in (("train", TRAIN), ("test", TEST)):
        status = collections.Counter(out["status"] for _, _, out in rows)
        used = {c["function"] for _, _, out in rows for c in out["calls"]}
        print(f"{split}: {len(rows)} rows  {dict(status)}  functions covered {len(used)}/{len(FUNCTIONS)}")
        missing = sorted(set(FUNCTIONS) - used)
        if missing:
            print(f"  not covered: {', '.join(missing)}")
    print(f"system prompt: {len(SYSTEM_PROMPT)} chars (~{len(SYSTEM_PROMPT) // 4} tokens)")


if __name__ == "__main__":
    main()
