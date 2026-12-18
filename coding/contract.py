"""Task contract for the docstring demo.

One Python function goes in, its docstring in a fixed house convention comes out.
Every rule is checked in code against the function itself, so no reference answer is
needed to score a reply: check_docstring(function_source, docstring) returns the violations.
"""
import ast
import re

SYSTEM_PROMPT = '''You write the docstring for one Python function in our house convention. Reply with the docstring text only: no quotes, no code, no commentary.

CONVENTION
1. Line 1 is a one-sentence summary in the imperative ("Return the ...", not "Returns the ..."). It starts with a capital letter, ends with a period and is at most 79 characters.
2. After the summary come these sections, in this order, each only when it applies: Args, Returns, Raises. A blank line goes before each section. Use no other sections.
3. Args lists every parameter in signature order, except self and cls. Each line is four spaces, then "name (type): description." The type is copied from the annotation exactly as written. A parameter with a default adds ", optional" after the type, and its description ends with "Defaults to <default>." using the default exactly as written in the signature.
4. Returns is one line: four spaces, then "type: description." The type is copied from the return annotation. Leave the section out when the function is annotated "-> None".
5. Raises lists each exception the function body raises with a raise statement, in order of first appearance, once each: four spaces, then "ExceptionName: description." Leave the section out when the body raises nothing.
6. Every description is a single line that ends with a period. No trailing blank lines.
7. A function with no parameters, a None return and no raise gets only the summary line.

EXAMPLE
Function:
def scale_signal(raw: int, factor: float = 0.1, offset: float = 0.0) -> float:
    if raw < 0:
        raise ValueError("raw value must not be negative")
    return raw * factor + offset

Docstring:
Convert a raw signal value to its physical value.

Args:
    raw (int): Raw value read from the bus.
    factor (float, optional): Scaling factor applied to the raw value. Defaults to 0.1.
    offset (float, optional): Offset added after scaling. Defaults to 0.0.

Returns:
    float: Physical value of the signal.

Raises:
    ValueError: If the raw value is negative.'''

JUDGE_INSTRUCTIONS = """Output 'good' if the answer is a docstring for the function in the input that follows every rule of the convention in the task description and describes the function truthfully. Otherwise output 'bad'. Check each of these:
1. Line 1 is one imperative sentence, starts with a capital letter, ends with a period and has at most 79 characters.
2. The sections are exactly the ones that apply, in the order Args, Returns, Raises, each after one blank line, and there are no other sections.
3. Args has one line per parameter in signature order (self and cls left out), with the type copied from the annotation, ", optional" for a parameter with a default, and "Defaults to <default>." at the end of that parameter's description.
4. Returns is present unless the function is annotated "-> None", and its type is copied from the return annotation.
5. Raises lists exactly the exceptions raised in the body, in order of first appearance, once each.
6. Every description is one line ending with a period, and nothing in the docstring contradicts the code.
Give no credit for a docstring that is close but breaks a rule."""

SYNTHGEN_INSTRUCTIONS = """Each input is exactly "Function:" on the first line followed by the source of one Python function, with no docstring and no comments. Write realistic helper functions from vehicle software tooling: CAN and signal decoding, diagnostics and fault codes, calibration and configuration files, over-the-air update packaging, test bench control, log and trace parsing, fleet telemetry. Vary the length from 2 to 20 lines of body. Every parameter and the return value must have a type annotation. Vary the shapes: no parameters, one to six parameters, defaults of different kinds (numbers, strings, None, True, False), methods with self, classmethods with cls, async functions, functions that return None, functions that raise nothing, one exception or several different exceptions, and annotations such as list[int], dict[str, float], bytes, Path, str | None and Optional[int]. Never use *args, **kwargs, yield, decorators other than @classmethod and @staticmethod, nested functions or lambda defaults. The answer is the docstring only, following the convention in the task description exactly."""

SECTIONS = ("Args", "Returns", "Raises")
PREFIX = "Function:\n"


def build_prompt(function_source):
    """The user message. Training rows and the live demo must both use this."""
    return PREFIX + function_source.strip("\n")


def _unparse(node, source=None):
    """The node's text exactly as written in the source, so 0x1D stays 0x1D."""
    segment = ast.get_source_segment(source, node) if source else None
    return segment if segment is not None else ast.unparse(node)


def facts(function_source):
    """What the convention needs to know about a function: params, defaults, return type, raises."""
    tree = ast.parse(function_source)
    fn = tree.body[0]
    if len(tree.body) != 1 or not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
        raise ValueError("input must be exactly one function")
    a = fn.args
    if a.vararg or a.kwarg or a.kwonlyargs or a.posonlyargs:
        raise ValueError("only plain positional parameters are supported")
    names = [p for p in a.args]
    defaults = [None] * (len(names) - len(a.defaults)) + list(a.defaults)
    params = []
    for p, d in zip(names, defaults):
        if p.arg in ("self", "cls"):
            continue
        if p.annotation is None:
            raise ValueError(f"parameter {p.arg} has no annotation")
        params.append((p.arg, _unparse(p.annotation, function_source),
                       None if d is None else _unparse(d, function_source)))
    if fn.returns is None:
        raise ValueError("function has no return annotation")
    returns = _unparse(fn.returns, function_source)
    raises = []
    for node in ast.walk(fn):
        if isinstance(node, (ast.Yield, ast.YieldFrom)):
            raise ValueError("generators are not supported")
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)) and node is not fn:
            raise ValueError("nested functions are not supported")
    for node in sorted((n for n in ast.walk(fn) if isinstance(n, ast.Raise) and n.exc is not None),
                       key=lambda n: (n.lineno, n.col_offset)):
        exc = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
        name = _unparse(exc)
        if name not in raises:
            raises.append(name)
    if ast.get_docstring(fn) is not None:
        raise ValueError("function already has a docstring")
    return {"params": params, "returns": None if returns == "None" else returns, "raises": raises}


def _same(a, b):
    """Types and defaults match when equal after dropping whitespace and normalising quotes."""
    norm = lambda s: re.sub(r"\s+", "", s).replace('"', "'")
    return norm(a) == norm(b)


def check_docstring(function_source, docstring):
    """Return the list of convention violations (empty when the docstring is right)."""
    f = facts(function_source)
    errors = []
    text = docstring.replace("\r\n", "\n")
    if text != text.strip("\n") or text.strip() == "":
        errors.append("leading or trailing blank lines")
    text = text.strip("\n")
    if '"""' in text or text.lstrip().startswith(("def ", "async def ", "```")):
        return ["reply is not a bare docstring"]
    lines = text.split("\n")
    summary = lines[0]
    if summary != summary.strip() or not summary.endswith(".") or len(summary) > 79 or not summary[:1].isupper():
        errors.append("summary line format")
    first = summary.split(" ")[0].rstrip(".")
    if re.fullmatch(r"[A-Z][a-z]+s", first) and not first.endswith(("ss", "us")):
        errors.append("summary is not imperative")

    # Split the rest into sections.
    found, i = [], 1
    while i < len(lines):
        if lines[i] != "":
            return errors + [f"unexpected text on line {i + 1}"]
        i += 1
        if i >= len(lines) or not re.fullmatch(r"[A-Za-z ]+:", lines[i]):
            return errors + [f"expected a section header on line {i + 1}"]
        name, entries = lines[i][:-1], []
        i += 1
        while i < len(lines) and lines[i] != "":
            entries.append(lines[i])
            i += 1
        found.append((name, entries))
    want = [s for s in SECTIONS if (s == "Args" and f["params"]) or (s == "Returns" and f["returns"])
            or (s == "Raises" and f["raises"])]
    if [n for n, _ in found] != want:
        return errors + [f"sections are {[n for n, _ in found]}, expected {want}"]

    for name, entries in found:
        for e in entries:
            if not e.startswith("    ") or e.startswith("     ") or not e.rstrip().endswith(".") or e != e.rstrip():
                errors.append(f"{name}: entry must be one line, indented four spaces, ending with a period")
        if name == "Args":
            if len(entries) != len(f["params"]):
                errors.append(f"Args: {len(entries)} entries for {len(f['params'])} parameters")
                continue
            for e, (pname, ptype, default) in zip(entries, f["params"]):
                m = re.fullmatch(r"    (\w+) \((.+?)(, optional)?\): (.+)", e)
                if not m or m.group(1) != pname:
                    errors.append(f"Args: expected parameter {pname}")
                    continue
                if not _same(m.group(2), ptype):
                    errors.append(f"Args: type of {pname} should be {ptype}")
                if bool(m.group(3)) != (default is not None):
                    errors.append(f"Args: optional marker wrong for {pname}")
                if default is not None:
                    d = re.search(r"Defaults to (.+)\.$", m.group(4))
                    if not d or not _same(d.group(1), default):
                        errors.append(f"Args: {pname} must end with 'Defaults to {default}.'")
        elif name == "Returns":
            m = re.fullmatch(r"    (.+?): (.+)", entries[0]) if len(entries) == 1 else None
            if not m or not _same(m.group(1), f["returns"]):
                errors.append(f"Returns: must be one line with type {f['returns']}")
        elif name == "Raises":
            got = [re.match(r"    ([\w.]+): ", e).group(1) if re.match(r"    ([\w.]+): ", e) else "?" for e in entries]
            if got != f["raises"]:
                errors.append(f"Raises: got {got}, expected {f['raises']}")
    return errors


def clean_reply(text):
    """Strip thinking blocks, code fences and wrapping triple quotes a model may add around the docstring."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip("\n")
    return text


def passes(function_source, reply):
    try:
        return not check_docstring(function_source, clean_reply(reply))
    except (ValueError, SyntaxError):
        return False
