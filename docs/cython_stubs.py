# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

"""
sphinx-autoapi reads Python files only. This makes a copy of the package for it, in which
stubs take the place of Cython files: the classes, functions and docstrings that Python can
see, each on the line that it has in the Cython file.
"""

import ast
import pathlib
import re
import shutil

FUNCTION = re.compile(r"^( *)(def|cpdef) ")
C_ONLY = re.compile(
    r"^ *(cdef (?!class )|cimport |from \S+ cimport |@cython|def __cinit__)"
)


def _end_of_statement(lines, i):
    """The line after the statement that begins on line i, without its indented block."""
    depth, quote = 0, None
    while i < len(lines):
        line, j = lines[i], 0
        while j < len(line):
            if quote is not None:
                if line[j] == "\\":
                    j += 1
                elif line.startswith(quote, j):
                    j += len(quote) - 1
                    quote = None
            elif line[j] == "#":
                break
            elif line[j] in "\"'":
                quote = line[j] * 3 if line.startswith(line[j] * 3, j) else line[j]
                j += len(quote) - 1
            elif line[j] in "([{":
                depth += 1
            elif line[j] in ")]}":
                depth -= 1
            j += 1
        i += 1
        if depth == 0 and quote is None and not line.endswith("\\"):
            return i
    return i


def _end_of_block(lines, i, indent):
    while i < len(lines) and (
        not lines[i].strip() or len(lines[i]) - len(lines[i].lstrip()) > indent
    ):
        i += 1
    return i


def _parameter(match):
    """`Index offsets` becomes `offsets: Index`, and `object where` becomes `where`"""
    ctype, name = match[1], match[2]
    return name if ctype == "object" else f"{name}: {ctype}"


def _signature(text):
    result = re.match(r"^ *cpdef ([\w.]+) (?=\w+\()", text)
    text = re.sub(r"^( *)cpdef (?:[\w.]+ )?(?=\w+\()", r"\1def ", text)
    text = re.sub(r"(?<=[(,\n ])([A-Za-z_][\w.]*) (\w+)(?=\s*[,)=])", _parameter, text)
    text = re.sub(r"\)( noexcept| except\??[^:]*):\s*$", "):", text)
    if result and result[1] != "object" and "->" not in text:
        text = re.sub(r"\):\s*$", f") -> {result[1]}:", text)
    return text


def stub(source):
    lines = source.split("\n")
    out = [""] * len(lines)
    classes = []
    i = 0
    while i < len(lines):
        line = lines[i]
        indent = len(line) - len(line.lstrip())
        after = _end_of_statement(lines, i)
        if not line.strip() or line.lstrip().startswith("#") or C_ONLY.match(line):
            if line.rstrip().endswith(":") or (
                C_ONLY.match(line) and lines[after - 1].rstrip().endswith(":")
            ):
                after = _end_of_block(lines, after, indent)
        elif FUNCTION.match(line):
            text = _signature("\n".join(lines[i:after]))
            out[i:after] = text.split("\n")
            if not re.sub(r"\s+#.*", "", lines[after - 1]).rstrip().endswith(":"):
                # its body is on the same line
                i = after
                continue
            body = after
            while not lines[body].strip():
                body += 1
            end = _end_of_block(lines, after, indent)
            if lines[body].lstrip().startswith(('"""', 'r"""')):
                stop = _end_of_statement(lines, body)
                out[body:stop] = lines[body:stop]
            else:
                out[body] = " " * (indent + 4) + "..."
            after = end
        elif re.match(r"^(cdef )?class ", line):
            out[i:after] = [re.sub(r"^cdef ", "", x) for x in lines[i:after]]
            classes.append((after, _end_of_block(lines, after, indent)))
        elif line.startswith('    """') and lines[i + 1] == "--":
            # the first line has the signature of an extension type for `inspect`
            out[i:after] = ['    """', "", *lines[i + 2 : after]]
        elif line.lstrip().startswith("@") and C_ONLY.match(lines[after]):
            # the decorator of a C function
            pass
        elif (
            line.lstrip().startswith(('"""', "@"))
            or re.match(r"^(import|from) ", line)
            or (indent == 4 and re.match(r"^    \w+ = ", line))
        ):
            out[i:after] = lines[i:after]
        elif lines[after - 1].rstrip().endswith(":"):
            after = _end_of_block(lines, after, indent)
        i = after
    for start, stop in classes:
        if not any(x.strip() for x in out[start:stop]):
            out[start] = "    ..."
    text = "\n".join(out)
    ast.parse(text)
    return text


def write_sources(package, destination):
    """Copy the Python files of the package, and write stubs for its Cython files."""
    package, destination = pathlib.Path(package), pathlib.Path(destination)
    shutil.rmtree(destination, ignore_errors=True)
    for path in sorted(package.rglob("*")):
        target = destination / path.relative_to(package)
        if path.suffix == ".py":
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
    for path in sorted(package.rglob("*.pyx")):
        target = (destination / path.relative_to(package)).with_suffix(".py")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(stub(path.read_text(encoding="utf-8")), encoding="utf-8")


def original_path(path, package, destination):
    """The file in the package that a copy or stub was made from."""
    package = pathlib.Path(package)
    path = package / pathlib.Path(path).resolve().relative_to(
        pathlib.Path(destination).resolve()
    )
    cython = path.with_suffix(".pyx")
    return cython if cython.exists() else path
