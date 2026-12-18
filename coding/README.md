# Code documentation

One Python function goes in. Its docstring, in a fixed house style, comes out: a one-line summary, then only the sections that apply, every parameter with its type and default, the return type, and every error the code raises.

## Results

All three models documented the same 40 test functions, none of which were used in training. A docstring counts as right only if code confirms it matches the function exactly.

| Model | Right |
|---|---|
| Qwen3-1.7B before training | 15 of 40 |
| Large model that wrote the training data | 38 of 40 |
| Qwen3-1.7B after training | 39 of 40 |

The trained model gave the same result outside the platform: 39 of 40 running on a plain CPU with no graphics card.

What the untrained model got wrong:

- `stop_all()` takes nothing, returns nothing and raises nothing. It wrote "Args: None", "Returns: None" and "Raises: None" anyway.
- `clamp_torque(request, limit=250.0)` raises nothing. It added "Raises: ValueError".
- For `require_license()` it copied the summary line from the example in its instructions.

What the trained model still gets wrong: `write_register` can raise `IOError`, and the docstring leaves that out. It also sometimes adds plausible detail the code does not show.

## How the training data was made

The platform's large model turned 32 hand-written examples into 2,989 documented functions. Code checked every one against its own function and dropped the 347 that broke the style. The model was trained on the rest.

## Files

| File | What it is |
|---|---|
| `contract.py` | The house style, the instructions the model gets, and the checker that marks each docstring right or wrong |
| `seeds_train.txt`, `seeds_test.txt` | The hand-written examples: 32 for training, 40 for testing |
| `build_seed.py` | Checks every example and writes `seed/` |
| `seed/` | What gets uploaded to the platform |
| `eval_llamacpp.py` | Runs the 40 test functions through a model with llama.cpp |
| `results/` | Every docstring from every model |
| `page/index.html` | Before-and-after page with five example functions |
