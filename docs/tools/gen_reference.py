"""Generate the reference pages from the code, on every build (mkdocs-gen-files, mkdocs.yml):

- reference/tools.md: the options of the command line tools and of penner.tools, from the
  options structs of include/tools/tools/tools.h (types, defaults, comments) and the command line
  of apps/tools_cli.h (option names, help, allowed values);
- reference/python-functions.md: every function and class of the penner module, from the
  bindings (src/pybind.cpp, src/*/pybind.cpp), with the build options they need.

    python docs/tools/gen_reference.py --check

checks, without mkdocs, that every option of tools.h is on the command line and in the bindings
(src/tools/pybind.cpp), as tests/python/test_tools.py checks on a build.
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOLS_H = ROOT / "include" / "tools" / "tools" / "tools.h"
TOOLS_CLI = ROOT / "apps" / "tools_cli.h"
TOOLS_PYBIND = ROOT / "src" / "tools" / "pybind.cpp"
GITHUB = "https://github.com/geometryprocessing/penner-optimization/blob/main"


# ---------------------------------------------------------------------------------------------
# The tools


def parse_structs(text):
    """{struct: {"fields": [(name, type, default, doc)], "doc": str}} and {function: (struct,
    doc)} from tools.h."""
    structs, functions = {}, {}
    pending = []  # comment lines since the last declaration
    current = None
    for raw in text.splitlines():
        line = raw.strip()
        if current is None:
            m = re.match(r"struct (\w+)", line)
            if m:
                current = m.group(1)
                structs[current] = {"fields": [], "doc": " ".join(pending)}
                pending = []
                continue
            m = re.match(r"void (\w+)\(const (\w+)& options\);", line)
            if m:
                functions[m.group(1)] = (m.group(2), " ".join(pending))
                pending = []
                continue
            if line.startswith("///"):
                pending.append(line.lstrip("/").strip())
            elif not line.startswith("//"):
                pending = [] if line else pending
            continue
        if line.startswith("};"):
            current = None
            pending = []
            continue
        if line.startswith("//"):
            pending.append(line.lstrip("/").strip())
            continue
        m = re.match(r"([\w:]+)\s+(\w+)(?:\s*=\s*([^;]+))?;\s*(?:///<\s*(.*))?", line)
        if m:
            type_, name, default, doc = m.groups()
            docs = pending + ([doc] if doc else [])
            structs[current]["fields"].append((name, type_, default, " ".join(docs)))
            pending = []
    return structs, functions


def calls(body, prefix):
    """The calls in `body` that start with `prefix`, up to their closing parenthesis and the
    chained calls that follow, up to the semicolon."""
    out, i = [], 0
    while True:
        i = body.find(prefix, i)
        if i < 0:
            return out
        j = body.find(";", i)
        out.append(body[i:j])
        i = j


def strings(code):
    """The string literals of some C++ code, adjacent ones joined."""
    parts = re.findall(r'"((?:[^"\\]|\\.)*)"', code)
    return parts


def parse_cli(text):
    """{struct: {field: {"names": [...], "help": str, "flag": bool, "required": bool,
    "choices": [...]}}} from tools_cli.h."""
    out = {}
    for m in re.finditer(r"inline void add_options\(CLI::App& app, (\w+)& o\)\s*\{(.*?)\n\}", text, re.S):
        struct, body = m.group(1), m.group(2)
        fields = {}
        for call in calls(body, "app.add_"):
            kind = "flag" if call.startswith("app.add_flag") else "option"
            field = re.search(r"o\.(\w+)", call).group(1)
            head = call.split("->")[0]
            lits = strings(head)
            names = [n for n in lits[0].split(",")]
            help_ = "".join(lits[1:])
            choices = []
            member = re.search(r"IsMember\(\{([^}]*)\}\)", call)
            if member:
                choices = strings(member.group(1))
            fields[field] = {"names": names, "help": help_, "flag": kind == "flag",
                             "required": "->required()" in call, "choices": choices}
        if "add_log_level_option(app, o.log_level)" in body:
            levels = re.search(r'add_log_level_option.*?IsMember\(\{([^}]*)\}\)', text, re.S).group(1)
            fields["log_level"] = {"names": ["--log_level"], "help": "Level of logging", "flag": False,
                                   "required": False, "choices": strings(levels)}
        out[struct] = fields
    return out


def parse_pybind_fields(text):
    """{struct: [field names]} that penner.tools exposes."""
    out = {}
    for m in re.finditer(r"py::class_<(\w+)>\(tools, \"\w+\"\)(.*?);", text, re.S):
        out[m.group(1)] = re.findall(r"PENNER_FIELD\(\w+, (\w+)\)", m.group(2))
    return out


PYTHON_TYPES = {"std::string": "str", "bool": "bool", "int": "int", "double": "float"}


def tools_page():
    structs, functions = parse_structs(TOOLS_H.read_text())
    cli = parse_cli(TOOLS_CLI.read_text())
    lines = [
        "# Tools",
        "",
        "The command line tools and their Python equivalents, `penner.tools.<tool>(**options)`, "
        "take the same options and write the same files: the executables parse their command "
        "line into the options struct of "
        f"[`include/tools/tools/tools.h`]({GITHUB}/include/tools/tools/tools.h) and call the "
        "function of the same name, and the Python function fills the same struct from its "
        "keyword arguments. The keyword is the long option's name without the dashes; "
        "a flag is a `bool`, `True` to set it.",
        "",
        "```bash",
        "parametrize_seamless --mesh bunny.obj --field bunny.ffield --output_dir out --max_itr 100",
        "```",
        "",
        "```python",
        'penner.tools.parametrize_seamless(mesh="bunny.obj", field="bunny.ffield", output_dir="out", max_itr=100)',
        "```",
        "",
        "An unknown keyword is a `TypeError`; a failure raises a `RuntimeError` in Python and makes "
        "the executable exit with status 1. Each tool also prints its options with `--help`. "
        "This page is generated from the headers by `docs/tools/gen_reference.py`.",
        "",
        "| Tool | What it does |",
        "|---|---|",
    ]
    for name, (struct, doc) in functions.items():
        lines.append(f"| [`{name}`](#{name}) | {escape(purpose(structs[struct]['doc'], name))} |")
    lines.append("")
    for name, (struct, doc) in functions.items():
        lines += [f"## `{name}`", "", escape(purpose(structs[struct]["doc"], name)), ""]
        if doc:
            lines += [escape(doc), ""]
        lines += ["| Option | Python | Type | Default | Description |", "|---|---|---|---|---|"]
        for field, type_, default, fdoc in structs[struct]["fields"]:
            c = cli.get(struct, {}).get(field, {"names": [], "help": "", "flag": False,
                                                  "required": False, "choices": []})
            shown = [f"`--{field}`"] + [f"`{n}`" for n in c["names"] if n != f"--{field}" and not n.startswith("!")]
            shown += [f"`{n[1:]}`" for n in c["names"] if n.startswith("!")]
            option = ", ".join(dict.fromkeys(shown))
            # the struct's comment, else the command line's help
            description = sentence(fdoc or c["help"])
            if c["choices"]:
                description += " One of " + ", ".join(f"`{x}`" for x in c["choices"]) + "."
            if c["required"]:
                description += " Required."
            if default is None:
                shown_default = {"std::string": "empty", "bool": "`false`"}.get(type_, "—")
            else:
                shown_default = f"`{default.strip()}`"
            kind = "flag" if c["flag"] else PYTHON_TYPES.get(type_, type_)
            lines.append(f"| {option} | `{field}` | {kind} | {shown_default} | {escape(description)} |")
        lines.append("")
    return "\n".join(lines)


def purpose(doc, name):
    """A struct's comment without its "Options for <tool>: " prefix."""
    return sentence(re.sub(rf"^Options for {name}:\s*", "", doc))


def sentence(text):
    """Capitalized, with a final period."""
    text = text.strip()
    if not text:
        return text
    text = text[0].upper() + text[1:]
    return text if text.endswith((".", ")")) else text + "."


def escape(text):
    return text.replace("|", "\\|").replace("<", "&lt;").replace(">", "&gt;")


def check():
    structs, functions = parse_structs(TOOLS_H.read_text())
    cli = parse_cli(TOOLS_CLI.read_text())
    pybind = parse_pybind_fields(TOOLS_PYBIND.read_text())
    errors = []
    for name, (struct, _) in functions.items():
        fields = [f[0] for f in structs[struct]["fields"]]
        for f in fields:
            if f not in cli.get(struct, {}):
                errors.append(f"{name}: {f} is not on the command line (apps/tools_cli.h)")
            if f not in pybind.get(struct, []):
                errors.append(f"{name}: {f} is not in penner.tools (src/tools/pybind.cpp)")
            elif not any(n == f"--{f}" for n in cli.get(struct, {}).get(f, {}).get("names", [])):
                errors.append(f"{name}: {f}: no long option --{f}")
    return errors


# ---------------------------------------------------------------------------------------------
# The Python functions

GUARDS_IGNORED = {"PYBIND", "MULTIPRECISION"}
PYBIND_FILES = ["src/pybind.cpp"] + sorted(
    str(p.relative_to(ROOT)) for p in (ROOT / "src").glob("*/pybind.cpp"))


def conditions_at(text):
    """For each line of a C++ file, the preprocessor conditions it is compiled under (without the
    module-wide guards and the PENNER_WITH_<module> ones)."""
    out, stack = [], []
    for line in text.splitlines():
        s = line.strip()
        m = re.match(r"#\s*(ifdef|ifndef|if)\s+(.*)", s)
        if m:
            negate = m.group(1) == "ifndef" or m.group(2).strip().startswith("!")
            name = re.sub(r"[()!]|defined", "", m.group(2)).strip()
            stack.append([name, negate])
        elif re.match(r"#\s*else", s) and stack:
            stack[-1][1] = not stack[-1][1]
        elif re.match(r"#\s*endif", s) and stack:
            stack.pop()
        out.append([("not " if neg else "") + name for name, neg in stack
                    if name not in GUARDS_IGNORED and not name.startswith("PENNER_WITH_")])
    return out


def functions(text):
    """{name: (start, end)} of the functions of a C++ file that take a pybind11 module."""
    out = {}
    for m in re.finditer(r"^void (\w+)\((?:pybind11|py)::module& m\)\s*\{", text, re.M):
        depth, i = 1, m.end()
        while depth:
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            i += 1
        out[m.group(1)] = (m.start(), i)
    m = re.search(r"PYBIND11_MODULE\(penner, m\)\s*\{", text)
    if m:
        depth, i = 1, m.end()
        while depth:
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            i += 1
        out["PYBIND11_MODULE"] = (m.start(), i)
    return out


def bindings():
    """{file: [(kind, name, conditions)]}: the functions and classes the penner module binds,
    following the init functions from PYBIND11_MODULE; and the init functions never called."""
    texts = {f: (ROOT / f).read_text() for f in PYBIND_FILES}
    where = {}
    for f, text in texts.items():
        for name, span in functions(text).items():
            where[name] = (f, span)
    reached, todo = set(), ["PYBIND11_MODULE"]
    while todo:
        name = todo.pop()
        if name in reached or name not in where:
            continue
        reached.add(name)
        f, (a, b) = where[name]
        todo += re.findall(r"(?:\w+::)?(init_\w+_pybind)\(", texts[f][a:b])
    out = {f: [] for f in PYBIND_FILES}
    for name in reached:
        f, (a, b) = where[name]
        text = texts[f]
        lines = conditions_at(text)
        line_of = lambda pos: text.count("\n", 0, pos)
        # without line comments (blanked, so that offsets and line numbers stay)
        body = re.sub(r"//[^\n]*", lambda c: " " * len(c.group()), text[a:b])
        # module functions (m.def, and tools.def in penner.tools), not the methods chained on a
        # class_
        for m in re.finditer(r'\b(?:m|tools)\.def\(\s*"(\w+)"|add_tool<\w+>\(\s*\w+,\s*"(\w+)"', body):
            out[f].append(("function", m.group(1) or m.group(2), lines[line_of(a + m.start())]))
        # class_<T>(m, "Name") or class_<T> variable(m, "Name")
        for m in re.finditer(r'class_<.*?>\s*(?:\w+\s*)?\(\s*\w+\s*,\s*"(\w+)"', body, re.S):
            out[f].append(("class", m.group(1), lines[line_of(a + m.start())]))
    unused = sorted(n for n in where if n not in reached)
    return out, unused


MODULES = {
    "src/pybind.cpp": "Core: metrics, parametrization and fields",
    "src/optimization/pybind.cpp": "Optimization",
    "src/holonomy/pybind.cpp": "Holonomy",
    "src/feature/pybind.cpp": "Feature",
    "src/resolution/pybind.cpp": "Resolution",
    "src/tools/pybind.cpp": "Tools (`penner.tools`)",
}


def functions_page():
    lines = [
        "# Python functions",
        "",
        "Every function and class of the `penner` module, by the file that binds it (generated "
        "from the bindings by `docs/tools/gen_reference.py`). They are in the module's "
        "namespace, `penner.<name>`, except the tools, in `penner.tools`. Most take and return "
        "NumPy arrays for Eigen matrices (`V`, `F`, `uv`, `FT`) and Python lists for "
        "`std::vector`; `help(penner.<name>)` shows a function's signature. The "
        "[Python API](../python-api.md) page explains the main ones.",
        "",
        "A condition next to a name is a compile definition the binding needs: `USE_COMISO`, "
        "`USE_SUITESPARSE`, `USE_UV_OPTIMIZATION` and `WITH_MPFR` come with "
        "[`PENNER_WITH_GPL=ON`](../getting-started/installation.md#build-options). "
        "`penner.features` tells what a build has.",
        "",
    ]
    found, _ = bindings()
    for rel in PYBIND_FILES:
        items = found.get(rel)
        if not items:
            continue
        lines += [f"## {MODULES.get(rel, rel)}", "", f"Bound in [`{rel}`]({GITHUB}/{rel}).", ""]
        for kind in ("class", "function"):
            seen = {}
            for k, n, c in items:
                if k == kind:
                    seen.setdefault(n, c)
            if not seen:
                continue
            lines.append(f"**{'Classes' if kind == 'class' else 'Functions'}**: " + ", ".join(
                f"`{n}`" + (f" ({', '.join(c)})" if c else "")
                for n, c in sorted(seen.items(), key=lambda x: x[0].lower())))
            lines.append("")
    return "\n".join(lines)


def main():
    if "--check" in sys.argv:
        errors = check()
        for e in errors:
            print(e, file=sys.stderr)
        print(f"{len(errors)} problems")
        return 1 if errors else 0
    print(tools_page())
    return 0


try:
    import mkdocs_gen_files
except ImportError:  # run as a script
    mkdocs_gen_files = None

if mkdocs_gen_files is not None and __name__ != "__main__":
    with mkdocs_gen_files.open("reference/tools.md", "w") as f:
        f.write(tools_page())
    mkdocs_gen_files.set_edit_path("reference/tools.md", "../include/tools/tools/tools.h")
    with mkdocs_gen_files.open("reference/python-functions.md", "w") as f:
        f.write(functions_page())

if __name__ == "__main__":
    sys.exit(main())
