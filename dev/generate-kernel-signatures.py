# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE


import contextlib
import datetime
import io
import os
import time

import yaml

CURRENT_DIR = os.path.dirname(os.path.realpath(__file__))


@contextlib.contextmanager
def write_if_changed(path):
    """Yield a buffer to write to; only touch the file if the content changed
    (ignoring the generation timestamp), so unchanged outputs keep their
    mtimes and don't trigger rebuilds."""
    buffer = io.StringIO()
    yield buffer
    content = buffer.getvalue()

    def strip_stamp(text):
        return [line for line in text.splitlines() if "AUTO GENERATED ON" not in line]

    if os.path.exists(path):
        with open(path) as file:
            if strip_stamp(file.read()) == strip_stamp(content):
                return
    with open(path, "w") as file:
        file.write(content)


def reproducible_datetime():
    timestamp = int(os.environ.get("SOURCE_DATE_EPOCH", time.time()))
    build_date = datetime.datetime.fromtimestamp(timestamp, tz=datetime.UTC)
    return build_date.isoformat().replace("T", " AT ")[:22]


def type_to_ctype(typename):
    is_const = False
    if "Const[" in typename:
        is_const = True
        typename = typename[len("Const[") : -1]
    count = 0
    while "List[" in typename:
        count += 1
        typename = typename[len("List[") : -1]
    typename = typename + "*" * count
    if is_const:
        typename = "const " + typename
    return typename


def include_kernels_h(specification):
    print("Generating include/awkward/kernels.h...")

    with write_if_changed(
        os.path.join(CURRENT_DIR, "..", "include", "awkward", "kernels.h"),
    ) as header:
        header.write(
            f"""// AUTO GENERATED ON {reproducible_datetime()}
// DO NOT EDIT BY HAND!
//
// To regenerate file, run
//
//     python dev/generate-kernel-signatures.py
//
// (It is usually run as part of pip install . or localbuild.py.)

#ifndef AWKWARD_KERNELS_H_
#define AWKWARD_KERNELS_H_

#include "awkward/common.h"

extern "C" {{

"""
        )
        for spec in specification["kernels"]:
            for childfunc in spec["specializations"]:
                header.write(" " * 2 + "EXPORT_SYMBOL ERROR\n")
                header.write(" " * 2 + childfunc["name"] + "(\n")
                for i, arg in enumerate(childfunc["args"]):
                    header.write(
                        " " * 4 + type_to_ctype(arg["type"]) + " " + arg["name"]
                    )
                    if i == (len(childfunc["args"]) - 1):
                        header.write(");\n")
                    else:
                        header.write(",\n")
            header.write("\n")
        header.write(
            """}

#endif // AWKWARD_KERNELS_H_
"""
        )

    print("           include/awkward/kernels.h.")


type_to_dtype = {
    "bool": "bool_",
    "int8": "int8",
    "uint8": "uint8",
    "int16": "int16",
    "uint16": "uint16",
    "int32": "int32",
    "uint32": "uint32",
    "int64": "int64",
    "uint64": "uint64",
    "float": "float32",
    "double": "float64",
    "long double": "longdouble",
}


def type_to_pytype(typename, special):
    if "Const[" in typename:
        typename = typename[len("Const[") : -1]
    count = 0
    while "List[" in typename:
        count += 1
        typename = typename[len("List[") : -1]
    if typename.endswith("_t"):
        typename = typename[:-2]
    if count != 0:
        special.append(type_to_dtype[typename])
    # "long double" is `c_longdouble` in ctypes
    return ("POINTER(" * count) + ("c_" + typename.replace(" ", "")) + (")" * count)


def kernel_signatures_py(specification):
    print("Generating src/awkward/_cpp/_kernel_signatures.py...")

    with write_if_changed(
        os.path.join(
            CURRENT_DIR,
            "..",
            "src",
            "awkward",
            "_cpp",
            "_kernel_signatures.py",
        ),
    ) as file:
        file.write(
            f"""# AUTO GENERATED ON {reproducible_datetime()}
# DO NOT EDIT BY HAND!
#
# To regenerate file, run
#
#     python dev/generate-kernel-signatures.py
#
# (It is usually run as part of pip install . or localbuild.py.)

# fmt: off

from ctypes import (
    POINTER,
    Structure,
    c_bool,
    c_int8,
    c_uint8,
    c_int16,
    c_uint16,
    c_int32,
    c_uint32,
    c_int64,
    c_uint64,
    c_float,
    c_double,
    c_longdouble,
    c_char_p,
)

import numpy as np

from numpy import (
    bool_,
    int8,
    uint8,
    int16,
    uint16,
    int32,
    uint32,
    int64,
    uint64,
    float32,
    float64,
    longdouble,
)

class ERROR(Structure):
    _fields_ = [
        ("str", c_char_p),
        ("filename", c_char_p),
        ("id", c_int64),
        ("attempt", c_int64),
    ]


def by_signature(lib):
    out = {{}}
"""
        )

        for spec in specification["kernels"]:
            for childfunc in spec["specializations"]:
                special = [repr(spec["name"])]
                arglist = [
                    type_to_pytype(x["type"], special) for x in childfunc["args"]
                ]
                dirlist = [repr(x["dir"]) for x in childfunc["args"]]
                file.write(
                    """
    f = lib.{}
    f.argtypes = [{}]
    f.restype = ERROR
    f.dir = [{}]
    out[{}] = f
""".format(
                        str(childfunc["name"]),
                        ", ".join(arglist),
                        ", ".join(dirlist),
                        ", ".join(special),
                    )
                )

        file.write(
            """
    return out
"""
        )

    print("           src/awkward/_cpp/_kernel_signatures.py...")


def parse_type(typename):
    """The C type and the number of pointers."""
    pointers = typename.count("List[")
    return typename.replace("Const[", "").replace("List[", "").rstrip("]"), pointers


# the names of the types in awkward._cpp.kernels
type_to_code = {
    "bool": "BOOL",
    "int8_t": "INT8",
    "uint8_t": "UINT8",
    "int16_t": "INT16",
    "uint16_t": "UINT16",
    "int32_t": "INT32",
    "uint32_t": "UINT32",
    "int64_t": "INT64",
    "uint64_t": "UINT64",
    "float": "FLOAT32",
    "double": "FLOAT64",
    "long double": "LONGDOUBLE",
}


def cython_type(typename):
    """A type of the specification in Cython."""
    name, pointers = parse_type(typename)
    if pointers:
        return type_to_ctype(typename).replace("bool", "cbool")
    return "bint" if name == "bool" else name


def convert(name, typename):
    """The conversion of a Python object to a C number."""
    if typename == "long double":
        return f"longdouble({name})"
    elif typename in ("bint", "float", "double"):
        return name
    else:
        return f"integer({name})"


def kernels_pxi(specification):
    """The generated parts of awkward._cpp.kernels: one function for each kernel name,
    which picks the specialization by the types of its arrays."""
    print("Generating src/awkward/_cpp/_kernel_{declarations,calls}.pxi...")

    banner = f"""# AUTO GENERATED ON {reproducible_datetime()}
# DO NOT EDIT BY HAND!
#
# To regenerate file, run
#
#     python dev/generate-kernel-signatures.py
#
# (It is usually run as part of pip install . or localbuild.py.)

"""
    directory = os.path.join(CURRENT_DIR, "..", "src", "awkward", "_cpp")
    with (
        write_if_changed(
            os.path.join(directory, "_kernel_declarations.pxi")
        ) as declarations,
        write_if_changed(os.path.join(directory, "_kernel_calls.pxi")) as calls,
    ):
        declarations.write(banner)
        calls.write(banner + 'cdef extern from "awkward/kernels.h" nogil:\n')

        for spec in specification["kernels"]:
            for childfunc in spec["specializations"]:
                # a kernel can have the same name as the function that calls it
                name = childfunc["name"]
                args = ", ".join(cython_type(x["type"]) for x in childfunc["args"])
                calls.write(f'    ERROR c_{name} "{name}"({args})\n')

        for spec in specification["kernels"]:
            args = ", ".join(
                f"object {x['name']}" for x in spec["specializations"][0]["args"]
            )
            signature = f"cdef object {spec['name']}(\n    Backend backend, {args}\n)"
            declarations.write(signature + "\n")
            calls.write(f"\n\n{signature}:\n")
            write_call(spec, calls)

    print("           src/awkward/_cpp/_kernel_{declarations,calls}.pxi.")


def write_call(spec, file):
    functions = spec["specializations"]
    names = [x["name"] for x in functions[0]["args"]]
    # the types of each argument, one for each specialization
    types = {
        name: [x["args"][i]["type"] for x in functions] for i, name in enumerate(names)
    }
    pointers = {name: parse_type(types[name][0])[1] for name in names}
    arrays = [name for name in names if pointers[name]]
    # what an array of pointers points to cannot be seen in the array
    keys = [name for name in names if pointers[name] == 1]
    numbers = [name for name in names if not pointers[name]]
    # numbers that have another type in each specialization
    varying = [name for name in numbers if len(set(types[name])) > 1]

    file.write("    if not backend.known_data:\n")
    file.write(f"        return touch(({', '.join(names)}))\n")
    for name in arrays:
        file.write(f"    cdef cnp.ndarray _{name} = buffer({name})\n")
    for name in numbers:
        if name in varying:
            for typename in sorted(set(types[name])):
                variable = f"_{name}_{type_to_code[typename].lower()}"
                file.write(f"    cdef {typename} {variable}\n")
        else:
            typename = cython_type(types[name][0])
            file.write(f"    cdef {typename} _{name} = {convert(name, typename)}\n")
    codes = ", ".join(f"t{i} = type_of(_{name})" for i, name in enumerate(keys))
    file.write(f"    cdef int {codes}\n")
    file.write("    cdef ERROR err\n")

    for which, function in enumerate(functions):
        condition = " and ".join(
            f"t{i} == {type_to_code[parse_type(types[name][which])[0]]}"
            for i, name in enumerate(keys)
        )
        file.write(f"    {'elif' if which else 'if'} {condition}:\n")
        args = []
        for name in names:
            if name in arrays:
                args.append(
                    f"<{cython_type(types[name][which])}>cnp.PyArray_DATA(_{name})"
                )
            elif name in varying:
                typename = types[name][which]
                variable = f"_{name}_{type_to_code[typename].lower()}"
                file.write(f"        {variable} = {convert(name, typename)}\n")
                args.append(variable)
            else:
                args.append(f"_{name}")
        file.write(f"        with nogil:\n            err = c_{function['name']}(\n")
        file.write("".join(f"                {arg},\n" for arg in args))
        file.write("            )\n")

    file.write("    else:\n")
    keynames = "".join(f"_{name}, " for name in keys)
    file.write(f"        no_kernel({spec['name']!r}, ({keynames}))\n")
    file.write("    return None if err.str == NULL else failure(err)\n")


if __name__ == "__main__":
    with open(os.path.join(CURRENT_DIR, "..", "kernel-specification.yml")) as specfile:
        specification = yaml.safe_load(specfile)
    include_kernels_h(specification)
    kernel_signatures_py(specification)
    kernels_pxi(specification)
