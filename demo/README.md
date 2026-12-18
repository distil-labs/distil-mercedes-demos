# In-car voice commands

One spoken command and the seat it came from go in. The exact vehicle functions and settings come out, or the model asks back when the command is unclear. The car has 41 functions across climate, seats, lighting, windows, media, navigation, phone and vehicle settings.

## Results

All three models answered the same 76 test commands, none of which were used in training. A command counts as right only if the whole answer is right: every function, every setting, and the question when the model asks back.

| Model | Right |
|---|---|
| Qwen3-1.7B before training | 38 of 76 |
| Large model that wrote the training data | 55 of 76 |
| Qwen3-1.7B after training | 71 of 76 |

The trained model did almost as well outside the platform: 70 of 76 running on a plain CPU with no graphics card.

The platform does not hand out the untrained model's individual answers, so `results/untrained.jsonl` comes from a separate run on a plain CPU, where it got 40 of 76.

What the untrained model got wrong:

- It never asked back. "Heating on please" became seat heating.
- It invented values and names: seat heating level 5 on a 0 to 3 scale, a function called `set_door_lock`.
- It picked the wrong function: "Stop the navigation" became "navigate to work".
- It acted on things the car cannot do: "Open the glovebox" opened the trunk.

The five commands the trained model still gets wrong:

| Command | Right answer | What it did |
|---|---|---|
| "its boiling in here" | Temperature down | Asked which function |
| "hey um seat ventilation to one please" | Seat ventilation level 1 | Asked for the level |
| "Play the latest episode of The Daily." | Play "latest episode of The Daily" | Played "Daily" |
| "Take me there." | Ask for the destination | Asked, but in the wrong format |
| "Turn on the reading light for the driver and sing me a song." | Reading light on, ignore the song | Asked about media |

## Files

| File | What it is |
|---|---|
| `contract.py` | The function catalog, the instructions the model gets, and the checker that marks each answer right or wrong |
| `seeds.py` | The hand-written examples: 96 for training, 76 for testing |
| `build_seed.py` | Checks every example against the catalog and writes `seed/` |
| `seed/` | What gets uploaded to the platform |
| `eval.py` | Runs the 76 test commands through a model and reports how many it got right |
| `eval_llamacpp.py` | The same test through llama.cpp |
| `results/` | Every answer from every model |
| `local/Modelfile` | Runs the trained model in Ollama |
| `page/index.html` | Before-and-after page with ten example commands |
| `dashboard/index.html` | Cabin dashboard that replays recorded answers from both models. `dashboard/live-demo.mp4` is a screen recording |

## Run it

Rebuild the upload folder after any change to `contract.py` or `seeds.py`:

```bash
python3 build_seed.py
```

Upload it, generate training data and train:

```bash
distil dataset create --data ./seed
```

```bash
distil dataset generate-synthetic-data-train <dataset-id>
```

```bash
distil slm create-from-dataset <generated-dataset-id>
```

Test the untrained model on your own machine:

```bash
python3 eval.py --ollama qwen3:1.7b
```

To test the trained model, download it from the platform and convert it with llama.cpp:

```bash
python convert_lora_to_gguf.py model-adapter --base-model-id Qwen/Qwen3-1.7B --outtype f16 --outfile incar-adapter-f16.gguf
```

Put `incar-adapter-f16.gguf` in `local/`, then:

```bash
cd local && ollama create incar -f Modelfile
```

```bash
cd .. && python3 eval.py --ollama incar
```
