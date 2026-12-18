"""Task contract for the in-car voice command demo.

Single source of truth for the function catalog, the system prompt, the prompt
builder, the output format and the scorer. Seeds, training rows and the live
demo all go through build_prompt(), so the model always sees identical input.
"""
import json
import re

SEATS = ["front_left", "front_right", "rear_left", "rear_right"]
ZONES = SEATS + ["front", "rear", "all"]
ON_OFF = ["on", "off"]
UP_DOWN = ["up", "down"]
OPEN_CLOSED = ["open", "closed"]

# (group, function, [(arg, spec), ...], on_default, note)
# spec is "zone", "text", a list of allowed strings, or an inclusive (lo, hi) integer range.
_CATALOG = [
    ("Climate", "set_temperature", [("zone", "zone"), ("celsius", (16, 28))], None, ""),
    ("Climate", "adjust_temperature", [("zone", "zone"), ("direction", UP_DOWN)], None, ""),
    ("Climate", "set_fan_speed", [("level", (0, 5))], 3, ""),
    ("Climate", "adjust_fan_speed", [("direction", UP_DOWN)], None, ""),
    ("Climate", "set_air_conditioning", [("state", ON_OFF)], None, ""),
    ("Climate", "set_air_recirculation", [("state", ON_OFF)], None, ""),
    ("Climate", "set_defrost", [("target", ["windshield", "rear_window"]), ("state", ON_OFF)], None, ""),
    ("Seats", "set_seat_heating", [("zone", "zone"), ("level", (0, 3))], 2, ""),
    ("Seats", "set_seat_ventilation", [("zone", "zone"), ("level", (0, 3))], 2, "seat cooling"),
    ("Seats", "set_seat_massage", [("zone", "zone"), ("program", ["off", "relax", "activate", "wave"])], None, ""),
    ("Seats", "set_steering_wheel_heating", [("state", ON_OFF)], None, ""),
    ("Lighting", "set_ambient_light_color",
     [("color", ["warm_white", "cool_white", "red", "orange", "blue", "green", "purple"])], None, ""),
    ("Lighting", "set_ambient_light_brightness", [("level", (0, 5))], 3, ""),
    ("Lighting", "set_reading_light", [("zone", "zone"), ("state", ON_OFF)], None, ""),
    ("Windows and roof", "set_window", [("zone", "zone"), ("position", ["open", "half", "closed"])], None, ""),
    ("Windows and roof", "set_sunroof", [("position", ["open", "tilt", "closed"])], None, ""),
    ("Windows and roof", "set_sunshade", [("target", ["roof", "rear_window"]), ("position", OPEN_CLOSED)], None,
     "shade or blind"),
    ("Windows and roof", "set_trunk", [("position", OPEN_CLOSED)], None, "trunk, boot or tailgate"),
    ("Windows and roof", "set_door_locks", [("state", ["locked", "unlocked"])], None, ""),
    ("Windows and roof", "set_child_lock", [("state", ON_OFF)], None, ""),
    ("Media", "set_volume", [("level", (0, 30))], None, ""),
    ("Media", "adjust_volume", [("direction", UP_DOWN)], None, ""),
    ("Media", "set_mute", [("state", ON_OFF)], None, ""),
    ("Media", "media_control", [("action", ["play", "pause", "next", "previous"])], None, ""),
    ("Media", "play_media", [("query", "text")], None, "a named song, artist, album, podcast or station"),
    ("Media", "set_audio_source", [("source", ["radio", "bluetooth", "usb", "streaming"])], None, ""),
    ("Navigation", "navigate_to", [("destination", "text")], None, ""),
    ("Navigation", "navigate_to_saved", [("place", ["home", "work"])], None, "work is also the office"),
    ("Navigation", "cancel_navigation", [], None, ""),
    ("Navigation", "find_nearby",
     [("category", ["charging_station", "fuel_station", "parking", "restaurant", "coffee"])], None, ""),
    ("Navigation", "set_voice_guidance", [("state", ON_OFF)], None, ""),
    ("Phone", "call_contact", [("name", "text")], None, ""),
    ("Phone", "call_control", [("action", ["answer", "decline", "end"])], None, ""),
    ("Vehicle and display", "set_drive_mode", [("mode", ["comfort", "sport", "eco"])], None, ""),
    ("Vehicle and display", "set_wipers", [("mode", ["off", "auto", "slow", "fast"])], None, ""),
    ("Vehicle and display", "set_display_brightness", [("level", (0, 10))], None, ""),
    ("Vehicle and display", "adjust_display_brightness", [("direction", UP_DOWN)], None, ""),
    ("Vehicle and display", "set_display_mode", [("mode", ["day", "night", "auto"])], None, ""),
    ("Vehicle and display", "set_head_up_display", [("state", ON_OFF)], None, ""),
    ("Vehicle and display", "set_charge_limit", [("percent", (50, 100))], None, ""),
    ("Vehicle and display", "set_charge_port", [("position", OPEN_CLOSED)], None, ""),
]

FUNCTIONS = {name: dict(args) for _, name, args, _, _ in _CATALOG}
TEXT_ARGS = {(name, arg) for name, args in FUNCTIONS.items() for arg, spec in args.items() if spec == "text"}
ASKS = {"function"} | {f"{name}.{arg}" for name, args in FUNCTIONS.items() for arg in args if args[arg] != "zone"}


def _catalog_text():
    lines, group = [], None
    for g, name, args, on, note in _CATALOG:
        if g != group:
            lines.append(("\n" if lines else "") + g)
            group = g
        parts = []
        for arg, spec in args:
            if spec == "zone":
                parts.append("zone")
            elif spec == "text":
                parts.append(f"{arg}: text")
            elif isinstance(spec, tuple):
                parts.append(f"{arg}: {spec[0]}-{spec[1]}")
            else:
                parts.append(f"{arg}: " + "|".join(spec))
        if on is not None:
            parts.append(f"on={on}")
        lines.append(f"{name}({', '.join(parts)})" + (f"  # {note}" if note else ""))
    return "\n".join(lines)


SYSTEM_PROMPT = f"""You turn one transcribed in-car voice command into vehicle function calls. Reply with a single JSON object and nothing else.

INPUT
Speaker seat: where the command was spoken. front_left is the driver, front_right the front passenger, rear_left and rear_right the back seats.
Command: the transcribed speech. It may have no punctuation, fillers, or numbers written as words.

OUTPUT
{{"status":"execute","calls":[{{"function":"<name>","args":{{"<arg>":<value>}}}}],"ask":null}}
status is one of:
- "execute": every request maps to a catalog function and all its arguments are known. One call per request, in the order spoken. "ask" is null.
- "clarify": a request fits more than one function, or a required argument is missing or outside its allowed values. "calls" is [] and "ask" names the first gap: "function" when the function is unclear, otherwise "<function>.<arg>".
- "unsupported": nothing in the command maps to a catalog function. "calls" is [] and "ask" is null.
If any request needs clarifying, the whole reply is "clarify" and nothing is executed. Otherwise requests that match no catalog function are dropped and the rest are executed.
Use only the functions, argument names and values in the catalog, with arguments in catalog order. Numbers are JSON integers.

CATALOG
zone is one of: {", ".join(ZONES)}.
"on=N" is the level used when the speaker says "on" without a level.

{_catalog_text()}

RULES
1. Zone. "driver" is front_left and "passenger" is front_right. "back" or "rear" is rear and "front" is front. "everyone", "all", "whole car", or a plural with no zone ("the windows", "the reading lights") is all. When no zone is named, use the speaker's seat.
2. Levels. "off" is 0. "on" with no level is the on default. "low" is 1, "medium" is the on default, and "high", "max" or "full" is the top value. A function with no on default needs an explicit value.
3. Relative requests use the matching adjust_ function. "warmer" and "cooler" always mean temperature, "louder" and "quieter" always mean volume. A relative request on a function with no adjust_ variant has no level, so clarify with that function's level argument.
4. Stated needs count only when the command has no explicit request: cold is adjust_temperature up, hot is adjust_temperature down, too loud is adjust_volume down, too quiet or cannot hear is adjust_volume up, a foggy windshield is set_defrost windshield on, hungry is find_nearby restaurant, low battery is find_nearby charging_station. With an explicit request in the same command, the stated need adds no call. Any other stated need is unsupported.
5. Unclear function. Clarify with "function" when the command does not say which function is meant: "heating" or "heat" on its own (seat, steering wheel or cabin), "the light", "brighter", "dimmer", "too bright" or "too dark" on their own (ambient, reading or display), "ventilation" on its own (fan or seat), and commands that name nothing ("turn it up", "open it").
6. Free text. destination, name and query are copied from the command word for word, without a leading "to" or "the".
7. Corrections. After "no", "no wait", "actually" or "I mean", the later value replaces the earlier one.

EXAMPLES
Speaker seat: rear_left
Command: open the window and turn the volume down
{{"status":"execute","calls":[{{"function":"set_window","args":{{"zone":"rear_left","position":"open"}}}},{{"function":"adjust_volume","args":{{"direction":"down"}}}}],"ask":null}}

Speaker seat: front_left
Command: switch the audio source
{{"status":"clarify","calls":[],"ask":"set_audio_source.source"}}

Speaker seat: front_right
Command: what is the capital of France
{{"status":"unsupported","calls":[],"ask":null}}"""

JUDGE_INSTRUCTIONS = """Output 'good' if the answer is exactly the JSON object the rules in the task description produce for this input. Otherwise output 'bad'. The answer is good only if every condition holds:
1. It is one valid JSON object with exactly the keys status, calls and ask, and no text outside it.
2. status is the one the rules require: execute, clarify or unsupported.
3. ask is null for execute and unsupported. For clarify it is "function" when the function is unclear, otherwise "<function>.<arg>" naming the first missing or out-of-range argument.
4. calls holds one call per request, in the order spoken, and is [] for clarify and unsupported.
5. Every call uses a function, argument names and values from the catalog. Zone, level, state, mode and other fixed values must be exactly what the rules give for this speaker seat and command. The free-text values destination, name and query must be copied from the command, ignoring letter case and a leading "the".
Give no credit for an answer that is close but uses a different function, zone or value."""

SYNTHGEN_INSTRUCTIONS = """Each input is exactly two lines: "Speaker seat: <seat>" then "Command: <transcribed speech>". Use all four seats (front_left, front_right, rear_left, rear_right), with front_left the most common. Commands are things people say out loud in a car, usually 2 to 15 words. Vary the register: polite full sentences, terse two-word commands, lowercase transcripts with no punctuation, numbers written as words, and British and American wording (boot and trunk). Put a filler such as "um" or "hey" in at most one command in five. Cover every function in the catalog and every zone word in rule 1. Include commands with two or three requests, commands with a correction (always a complete first request followed by the correction, never a fragment that starts with "no wait"), stated needs from rule 4 with and without an explicit request, unclear commands from rule 5, missing or out-of-range values, and requests the catalog cannot do. Never write a command about a real person's private data. The answer must follow the task description rules exactly, as compact JSON with no spaces."""


def build_prompt(seat, command):
    """The user message. Training rows and the live demo must both use this."""
    return f"Speaker seat: {seat}\nCommand: {command}"


def call(function, **args):
    return {"function": function, "args": args}


def execute(*calls):
    return {"status": "execute", "calls": list(calls), "ask": None}


def clarify(ask):
    return {"status": "clarify", "calls": [], "ask": ask}


def unsupported():
    return {"status": "unsupported", "calls": [], "ask": None}


def dump(out):
    return json.dumps(out, separators=(",", ":"), ensure_ascii=False)


def check_output(out, command=None):
    """Return a list of contract violations (empty when the output is valid)."""
    if not isinstance(out, dict) or list(out) != ["status", "calls", "ask"]:
        return ["keys must be exactly status, calls, ask in that order"]
    status, calls, ask = out["status"], out["calls"], out["ask"]
    errors = []
    if status not in ("execute", "clarify", "unsupported"):
        return [f"bad status {status!r}"]
    if not isinstance(calls, list):
        return ["calls must be a list"]
    if status == "execute":
        if not calls or ask is not None:
            errors.append("execute needs at least one call and ask=null")
    elif status == "clarify":
        if calls or ask not in ASKS:
            errors.append(f"clarify needs calls=[] and a valid ask, got {ask!r}")
    elif calls or ask is not None:
        errors.append("unsupported needs calls=[] and ask=null")
    for c in calls:
        if not isinstance(c, dict) or list(c) != ["function", "args"] or c["function"] not in FUNCTIONS:
            errors.append(f"bad call {c!r}")
            continue
        spec = FUNCTIONS[c["function"]]
        if not isinstance(c["args"], dict) or list(c["args"]) != list(spec):
            errors.append(f"{c['function']}: args must be {list(spec)} in that order")
            continue
        for arg, value in c["args"].items():
            s = spec[arg]
            if s == "zone":
                ok = value in ZONES
            elif s == "text":
                ok = isinstance(value, str) and value.strip() == value and value != ""
                if ok and re.match(r"(?i)(to|the)\s", value):
                    errors.append(f"{c['function']}.{arg}: drop the leading to/the in {value!r}")
                if ok and command is not None and value not in command:
                    errors.append(f"{c['function']}.{arg}: {value!r} is not copied from the command")
            elif isinstance(s, tuple):
                ok = type(value) is int and s[0] <= value <= s[1]
            else:
                ok = value in s
            if not ok:
                errors.append(f"{c['function']}.{arg}: bad value {value!r}")
    return errors


def parse_reply(text):
    """Pull the JSON object out of a model reply. Returns None if there is none."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        out = json.loads(text)
    except ValueError:
        return None
    return out if isinstance(out, dict) else None


def _norm(function, arg, value):
    if (function, arg) in TEXT_ARGS and isinstance(value, str):
        return re.sub(r"^the\s+", "", value.strip().lower())
    return value


def passes(prediction_text, reference_text):
    """Local copy of JUDGE_INSTRUCTIONS: strict field-level match."""
    pred, ref = parse_reply(prediction_text), json.loads(reference_text)
    if pred is None or set(pred) != {"status", "calls", "ask"}:
        return False
    if pred["status"] != ref["status"] or pred["ask"] != ref["ask"]:
        return False
    if not isinstance(pred["calls"], list) or len(pred["calls"]) != len(ref["calls"]):
        return False
    for p, r in zip(pred["calls"], ref["calls"]):
        if not isinstance(p, dict) or p.get("function") != r["function"] or not isinstance(p.get("args"), dict):
            return False
        if set(p["args"]) != set(r["args"]):
            return False
        for arg, value in r["args"].items():
            got = p["args"][arg]
            if type(got) is not type(value) or _norm(r["function"], arg, got) != _norm(r["function"], arg, value):
                return False
    return True
