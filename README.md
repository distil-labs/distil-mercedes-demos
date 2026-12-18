# distil labs: two small-model demos

Two small models (Qwen3, 1.7 billion parameters), each trained on the [distil labs](https://www.distillabs.ai) platform from about a hundred hand-written examples. Both were tested on examples they had never seen. All data in this repository is made up for the demos: no customer data and no customer code.

## In-car voice commands

A driver or passenger says something like "I'm cold, seat heating to three and ambient light to warm white." The model turns it into the exact vehicle functions and settings. When a command is unclear, such as "Heating on please", it asks which heating is meant instead of guessing.

- **Before training:** 38 of 76 test commands right.
- **After training:** 71 of 76 right.
- **The large model that wrote the training data:** 55 of 76 right.

Before training, the model never asked back. It guessed on every unclear command, invented settings (seat heating level 5 on a 0 to 3 scale) and sometimes broke the reply format. After training it asked back on 12 of the 13 unclear commands.

From uploading the examples to a trained and tested model took 1 hour 34 minutes.

Details and how to run it: [`demo/`](demo/README.md). Case slide: [`in-car-voice-case.pdf`](in-car-voice-case.pdf).

## Code documentation

The model writes the docstring for a Python function in a fixed house style: the right sections, every parameter with its type and default, and only the errors the code actually raises.

- **Before training:** 15 of 40 test functions in the right style.
- **After training:** 39 of 40.
- **The large model that wrote the training data:** 38 of 40.

Before training, the model added sections that did not apply ("Raises: None") and listed errors the code never raises.

Details: [`coding/`](coding/README.md). Case slide: [`coding-case.pdf`](coding-case.pdf).

## What is in the repository

| Path | What it is |
|---|---|
| `in-car-voice-case.pdf`, `coding-case.pdf` | One case slide for each demo |
| `demo/` | In-car voice commands: the task rules, the examples, the test script, the before-and-after page and the cabin dashboard |
| `coding/` | Code documentation: the task rules, the examples, the test script and the before-and-after page |

Each folder has a `results/` directory with every test answer from every model, so the numbers can be checked line by line.
