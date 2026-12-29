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
    """The C type, the number of pointers and whether it is const."""
    is_const = typename.startswith("Const[")
    if is_const:
        typename = typename[len("Const[") : -1]
    pointers = typename.count("List[")
    return typename.replace("List[", "").rstrip("]"), pointers, is_const


# NumPy type codes of awkward._cpp.kernels, see `init_codes` there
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

KERNELS_PXD = """
from libc.stdint cimport int64_t

from awkward._backends.backend cimport Backend


cdef class KernelError:
    cdef readonly bytes str
    cdef readonly bytes filename
    cdef readonly int64_t id
    cdef readonly int64_t attempt


"""

KERNELS_PYX = """
cimport numpy as cnp
from cpython.number cimport PyNumber_Index
from libc.stdint cimport (
    int8_t,
    int16_t,
    int32_t,
    int64_t,
    uint8_t,
    uint16_t,
    uint32_t,
    uint64_t,
)
from libcpp cimport bool as cbool

from awkward._backends.backend cimport Backend
from awkward._nplikes.array_like cimport MaterializableArray
from awkward._nplikes.typetracer cimport TypeTracerArray

import numpy

cnp.import_array()


cdef enum:
    UNSUPPORTED = 0
    BOOL
    INT8
    UINT8
    INT16
    UINT16
    INT32
    UINT32
    INT64
    UINT64
    FLOAT32
    FLOAT64
    LONGDOUBLE

cdef enum:
    NUM_TYPES = 24  # NPY_NTYPES_LEGACY

cdef int codes[NUM_TYPES]


cdef init_codes():
    # by kind and width: the same width has different numbers across platforms
    supported = {
        "b1": BOOL,
        "i1": INT8,
        "u1": UINT8,
        "i2": INT16,
        "u2": UINT16,
        "i4": INT32,
        "u4": UINT32,
        "i8": INT64,
        "u8": UINT64,
        "f4": FLOAT32,
        "f8": FLOAT64,
        # kernels treat dates and times as integers
        "M8": INT64,
        "m8": INT64,
    }
    cdef int num
    for num in range(NUM_TYPES):
        codes[num] = UNSUPPORTED
    for char in numpy.typecodes["All"]:
        dtype = numpy.dtype(char)
        codes[dtype.num] = supported.get(f"{dtype.kind}{dtype.itemsize}", UNSUPPORTED)
    codes[numpy.dtype(numpy.longdouble).num] = LONGDOUBLE


init_codes()


cdef inline int code(cnp.ndarray x) noexcept:
    cdef int num = cnp.PyArray_TYPE(x)
    return codes[num] if 0 <= num < NUM_TYPES else UNSUPPORTED


cdef cnp.ndarray buffer(object x):
    if type(x) is not cnp.ndarray and isinstance(x, MaterializableArray):
        x = x.materialize()
    if not isinstance(x, cnp.ndarray):
        raise AssertionError(
            f"Only NumPy buffers should be passed to Numpy Kernels, received {x}"
        )
    assert cnp.PyArray_IS_C_CONTIGUOUS(<cnp.ndarray>x), "kernel expects contiguous array"
    return <cnp.ndarray>x


cdef inline object integer(object x):
    # a C conversion would truncate a float instead of refusing it
    return x if type(x) is int else PyNumber_Index(x)


cdef long double longdouble(object x) except? -1:
    # not by way of a Python float, which is a double
    cdef cnp.ndarray array = numpy.asarray(x, dtype=numpy.longdouble)
    return (<long double*>cnp.PyArray_DATA(array))[0]


cdef object touch(tuple args):
    for arg in args:
        if isinstance(arg, TypeTracerArray):
            (<TypeTracerArray>arg).mark_data()


cdef class KernelError:
    pass


cdef object failure(ERROR err):
    cdef KernelError out = KernelError.__new__(KernelError)
    out.str = err.str
    out.filename = NULL_or_bytes(err.filename)
    out.id = err.identity
    out.attempt = err.attempt
    return out


cdef bytes NULL_or_bytes(const char* x):
    return None if x == NULL else <bytes>x


cdef object no_kernel(str name, tuple arrays):
    raise KeyError((name, *[x.dtype.type for x in arrays]))


cdef extern from "awkward/kernels.h" nogil:
    ctypedef struct ERROR:
        const char* str
        const char* filename
        int64_t identity
        int64_t attempt

"""


def kernels_pyx(specification):
    """Cython declarations of all kernels, and one function for each kernel name
    that picks the specialization by the types of its arrays."""
    print("Generating src/awkward/_cpp/kernels.pyx and kernels.pxd...")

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
        write_if_changed(os.path.join(directory, "kernels.pxd")) as pxd,
        write_if_changed(os.path.join(directory, "kernels.pyx")) as pyx,
    ):
        pxd.write(banner + KERNELS_PXD)
        pyx.write(banner + KERNELS_PYX)

        for spec in specification["kernels"]:
            for childfunc in spec["specializations"]:
                args = ", ".join(
                    type_to_ctype(x["type"]).replace("bool", "cbool")
                    for x in childfunc["args"]
                )
                # a kernel can have the same name as the function that dispatches to it
                name = childfunc["name"]
                pyx.write(f'    ERROR c_{name} "{name}"({args})\n')

        for spec in specification["kernels"]:
            write_dispatch(spec, pxd, pyx)

    print("           src/awkward/_cpp/kernels.pyx and kernels.pxd.")


def write_dispatch(spec, pxd, pyx):
    functions = spec["specializations"]
    names = [x["name"] for x in functions[0]["args"]]
    # the types of each argument, one for each specialization
    types = [
        [parse_type(function["args"][i]["type"]) for function in functions]
        for i in range(len(names))
    ]
    arrays = [i for i in range(len(names)) if types[i][0][1] > 0]
    scalars = [i for i in range(len(names)) if types[i][0][1] == 0]
    # what an array of pointers points to cannot be seen in the array
    keys = [i for i in arrays if types[i][0][1] == 1]
    signature = f"cdef object {spec['name']}(\n    Backend backend, {', '.join('object ' + x for x in names)}\n)"

    def convert(i, typename):
        if typename == "long double":
            return f"longdouble({names[i]})"
        elif typename == "bool":
            return f"<cbool>(<bint>{names[i]})"
        elif typename in ("float", "double"):
            return f"<{typename}>{names[i]}"
        else:
            return f"<{typename}>integer({names[i]})"

    pxd.write(signature + "\n")
    pyx.write(f"\n\n{signature}:\n")
    pyx.write("    if not backend.known_data:\n")
    pyx.write(f"        touch(({', '.join(names)},))\n        return None\n")
    for i in arrays:
        pyx.write(f"    cdef cnp.ndarray _{names[i]} = buffer({names[i]})\n")
    for i in keys:
        pyx.write(f"    cdef int t{i} = code(_{names[i]})\n")
    varying = [i for i in scalars if len({x[0] for x in types[i]}) > 1]
    for i in scalars:
        if i not in varying:
            typename = types[i][0][0]
            ctype = "cbool" if typename == "bool" else typename
            pyx.write(f"    cdef {ctype} s{i} = {convert(i, typename)}\n")
    for i in varying:
        for typename in sorted({x[0] for x in types[i]}):
            pyx.write(f"    cdef {typename} s{i}_{type_to_code[typename].lower()}\n")
    pyx.write("    cdef ERROR err\n")

    for which, function in enumerate(functions):
        condition = " and ".join(
            f"t{i} == {type_to_code[types[i][which][0]]}" for i in keys
        )
        pyx.write(f"    {'if' if which == 0 else 'elif'} {condition}:\n")
        args = []
        for i in range(len(names)):
            typename, pointers, is_const = types[i][which]
            if pointers:
                ctype = "cbool" if typename == "bool" else typename
                const = "const " if is_const else ""
                args.append(
                    f"<{const}{ctype}{'*' * pointers}>cnp.PyArray_DATA(_{names[i]})"
                )
            elif i in varying:
                variable = f"s{i}_{type_to_code[typename].lower()}"
                pyx.write(f"        {variable} = {convert(i, typename)}\n")
                args.append(variable)
            else:
                args.append(f"s{i}")
        pyx.write("        with nogil:\n")
        pyx.write(f"            err = c_{function['name']}(\n")
        for arg in args:
            pyx.write(f"                {arg},\n")
        pyx.write("            )\n")
    pyx.write("    else:\n")
    keynames = "".join(f"_{names[i]}, " for i in keys)
    pyx.write(f"        no_kernel({spec['name']!r}, ({keynames}))\n")
    pyx.write("    return None if err.str == NULL else failure(err)\n")


if __name__ == "__main__":
    with open(os.path.join(CURRENT_DIR, "..", "kernel-specification.yml")) as specfile:
        specification = yaml.safe_load(specfile)
    include_kernels_h(specification)
    kernel_signatures_py(specification)
    kernels_pyx(specification)
