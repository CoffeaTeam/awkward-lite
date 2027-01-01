# BSD 3-Clause License; see https://github.com/CoffeaTeam/awkward-lite/blob/main/LICENSE

cmake_minimum_required(VERSION 3.21...3.30)

if(NOT DEFINED SKBUILD)
  set(SKBUILD_PROJECT_NAME awkward)
  set(SKBUILD_PROJECT_VERSION 0.0.0)
endif()

# Project must be near the top
project(
  ${SKBUILD_PROJECT_NAME}
  LANGUAGES CXX
  VERSION ${SKBUILD_PROJECT_VERSION})

message(STATUS "CMake version ${CMAKE_VERSION}")
message(STATUS "CMAKE_BUILD_TYPE = ${CMAKE_BUILD_TYPE}")

if(CMAKE_CXX_COMPILER_ID MATCHES AppleClang AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL
                                                15)
  if(CMAKE_VERSION VERSION_LESS 3.29)
    message(WARNING "CMake should be 3.29+ to support AppleClang 15+. Trying anyway.")
  endif()
  set(CMAKE_LINKER_TYPE APPLE_CLASSIC)
endif()

# Optional: compile with -O2 instead of the default Release -O3. The flag is appended after the
# build-type flags, so the trailing -O2 overrides the earlier -O3 (GCC/Clang honour the last -O on
# the command line). Useful for checking that optimisation level doesn't change kernel results, and
# for faster builds. Enable with: python -m pip install -v . -C cmake.define.AWKWARD_O2=ON
option(AWKWARD_O2 "Compile with -O2 instead of the default -O3" OFF)
if(AWKWARD_O2)
  if(MSVC)
    add_compile_options(/O2)
  else()
    add_compile_options(-O2)
  endif()
  message(STATUS "AWKWARD_O2 enabled: compiling with -O2 (overrides the default -O3)")
endif()

find_package(Python 3.11 REQUIRED COMPONENTS Interpreter Development.Module NumPy)

# Generated artefacts (header-only copies, kernels.h, kernel signature tables, and kernel tests)
# are produced from kernel-specification.yml and header-only/ by the scripts in dev/.
option(AWKWARD_PREPARE "Generate the kernel artefacts from the sources" ON)
option(AWKWARD_KERNEL_TESTS "Generate the kernel tests, too" ON)
if(AWKWARD_PREPARE)
  set(prepare_scripts "dev/copy-cpp-headers.py" "dev/generate-kernel-signatures.py")
  set(prepare_inputs "${CMAKE_CURRENT_SOURCE_DIR}/kernel-specification.yml")

  # The kernel tests are not needed to build a wheel
  if(AWKWARD_KERNEL_TESTS)
    list(APPEND prepare_scripts "dev/generate-tests.py")
    list(APPEND prepare_inputs "${CMAKE_CURRENT_SOURCE_DIR}/kernel-test-data.json")
  endif()

  # Rerun configure (and hence generation) when any generation input changes
  foreach(script IN LISTS prepare_scripts)
    list(APPEND prepare_inputs "${CMAKE_CURRENT_SOURCE_DIR}/${script}")
  endforeach()
  file(GLOB_RECURSE header_only_sources CONFIGURE_DEPENDS
       "${CMAKE_CURRENT_SOURCE_DIR}/header-only/*")
  list(APPEND prepare_inputs ${header_only_sources})
  set_property(
    DIRECTORY
    APPEND
    PROPERTY CMAKE_CONFIGURE_DEPENDS ${prepare_inputs})

  # The scripts leave unchanged outputs untouched (content compare / mtime-preserving copies), so
  # running them on every configure doesn't trigger needless recompilation.
  foreach(script IN LISTS prepare_scripts)
    message(STATUS "Generating kernel artefacts: ${script}")
    execute_process(COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/${script}"
                    RESULT_VARIABLE prepare_result)
    if(NOT prepare_result EQUAL 0)
      message(
        FATAL_ERROR
          "${script} failed (exit code ${prepare_result}). Generating the kernel \
artefacts requires 'pyyaml' and 'numpy' in the build environment; these are installed \
automatically for isolated builds. Pass \
-DAWKWARD_PREPARE=OFF to skip generation if the artefacts already exist.")
    endif()
  endforeach()
endif()

# Check for generated artefacts (created above, or by `nox -s prepare` when AWKWARD_PREPARE is OFF)
foreach(artefact IN ITEMS "include/awkward/kernels.h" "src/awkward/_cpp/_kernel_calls.pxi")
  if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${artefact}")
    message(FATAL_ERROR "${artefact} is missing. It is generated from kernel-specification.yml; \
build with -DAWKWARD_PREPARE=ON or run `nox -s prepare -- --headers --signatures` first.")
  endif()
endforeach()

# Setup the RPATH for built libraries
if(APPLE)
  set(CMAKE_INSTALL_RPATH "@loader_path")
else()
  set(CMAKE_INSTALL_RPATH "\$ORIGIN")
endif()
set(CMAKE_BUILD_RPATH_USE_ORIGIN TRUE)

# Three tiers: cpu-kernels (extern "C" interface), libawkward (C++), and Python modules.
file(GLOB CPU_KERNEL_SOURCES CONFIGURE_DEPENDS "src/cpu-kernels/*.cpp")
file(GLOB_RECURSE LIBAWKWARD_SOURCES CONFIGURE_DEPENDS "src/libawkward/*.cpp")

# Shared properties
add_library(awkward-parent INTERFACE)
target_compile_definitions(awkward-parent INTERFACE VERSION_INFO="${SKBUILD_PROJECT_VERSION}")
target_include_directories(awkward-parent INTERFACE include)
target_compile_features(awkward-parent INTERFACE cxx_std_17)

# C++ dependencies (header-only): RapidJSON
target_include_directories(awkward-parent INTERFACE extern/rapidjson/include)

# C++ dependencies (header-only): GrowableBuffer
add_subdirectory(header-only EXCLUDE_FROM_ALL)
target_link_libraries(awkward-parent INTERFACE awkward::growable-buffer)

# WASM needs exceptions enabled
if(CMAKE_SYSTEM_NAME MATCHES Emscripten)
  set_property(
    TARGET awkward-parent
    APPEND
    PROPERTY INTERFACE_LINK_OPTIONS -fexceptions)
  set_property(
    TARGET awkward-parent
    APPEND
    PROPERTY INTERFACE_COMPILE_OPTIONS -fexceptions)
endif()

# First tier: cpu-kernels
add_library(awkward-cpu-kernels SHARED ${CPU_KERNEL_SOURCES})
target_link_libraries(awkward-cpu-kernels PUBLIC awkward-parent)
set_target_properties(
  awkward-cpu-kernels
  PROPERTIES CXX_VISIBILITY_PRESET hidden
             VISIBILITY_INLINES_HIDDEN ON
             CXX_EXTENSIONS NO)

# Second tier: libawkward
add_library(awkward SHARED ${LIBAWKWARD_SOURCES})
if(${CMAKE_CXX_COMPILER_ID} MATCHES "Clang")
  # Avoid emitting vtables in the dependent libraries
  target_compile_options(
    awkward
    PRIVATE -Werror=weak-vtables
            -Wweak-vtables
            -Wshorten-64-to-32
            -Wsign-compare
            -Wsign-conversion
            -Wshift-sign-overflow
            -Wreorder
            -Wrange-loop-analysis
            -Wconversion
            -Wunused)
endif()
target_link_libraries(awkward PUBLIC awkward-parent)
set_target_properties(
  awkward
  PROPERTIES CXX_VISIBILITY_PRESET hidden
             VISIBILITY_INLINES_HIDDEN ON
             CXX_EXTENSIONS NO)

# Third tier: Python modules.
find_package(pybind11 CONFIG REQUIRED)

# Install python bindings
file(GLOB LAYOUT_SOURCES "src/python/*.cpp")
pybind11_add_module(_ext MODULE ${LAYOUT_SOURCES})
target_link_libraries(_ext PRIVATE awkward)
set_target_properties(
  _ext
  PROPERTIES CXX_VISIBILITY_PRESET hidden
             VISIBILITY_INLINES_HIDDEN ON
             CXX_EXTENSIONS NO)

# This has to be passed explicitly to make Pyodide 0.28 happy
if(CMAKE_SYSTEM_NAME MATCHES Emscripten)
  target_link_options(_ext PRIVATE "-Wl,-rpath=\$ORIGIN")
endif()

# Cython modules: one extension module per .pyx file, installed next to where the file is

# These flags are not a cache variable: a build directory that is used again would keep the old
# ones
set(cython_flags
    -3
    --cplus
    -X
    annotation_typing=False
    # the generated `__setstate__` crashes if it does not get a tuple
    -X
    auto_pickle=False
    # methods check the type of `self`, as those of all extension types in C do
    -X
    binding=False
    -X
    embedsignature=True
    -X
    embedsignature.format=clinic
    -X
    freethreading_compatible=True
    # an object without values, from `cls.__new__(cls)`, raises an error instead of crashing
    -X
    nonecheck=True)
set(CYTHON_FLAGS
    ""
    CACHE STRING "More flags for Cython")
file(
  GLOB_RECURSE CYTHON_SOURCES CONFIGURE_DEPENDS
  RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}/src"
  "src/awkward/*.pyx")
foreach(source IN LISTS CYTHON_SOURCES)
  cmake_path(GET source PARENT_PATH package)
  cmake_path(GET source STEM name)
  string(REPLACE "/" "." module "${package}/${name}")
  set(generated "${CMAKE_CURRENT_BINARY_DIR}/cython/${package}/${name}.cpp")
  file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/cython/${package}")
  add_custom_command(
    OUTPUT "${generated}"
    DEPENDS "src/${source}"
    DEPFILE "${generated}.dep"
    COMMAND
      Python::Interpreter -m cython ${cython_flags} ${CYTHON_FLAGS} --depfile --module-name
      ${module} -I "${CMAKE_CURRENT_SOURCE_DIR}/src" "${CMAKE_CURRENT_SOURCE_DIR}/src/${source}"
      --output-file "${generated}"
    COMMENT "Cythonizing ${source}"
    VERBATIM)
  python_add_library(${module} MODULE WITH_SOABI "${generated}")
  target_include_directories(${module} PRIVATE include)
  target_link_libraries(${module} PRIVATE Python::NumPy)
  target_compile_features(${module} PRIVATE cxx_std_17)
  # Heap types, so that Python code can set attributes of the classes: vector's tests replace
  # methods, and dask-awkward sets `TypeTracerArray.runtime_typechecks`
  target_compile_definitions(${module} PRIVATE NPY_NO_DEPRECATED_API=NPY_2_0_API_VERSION
                                               CYTHON_USE_TYPE_SPECS=1)
  if(NOT MSVC)
    # Generated code has many warnings, but this one is a bug (of Cython 3.3)
    target_compile_options(
      ${module}
      PRIVATE
        $<IF:$<CXX_COMPILER_ID:Clang,AppleClang>,-Wno-everything;-Werror=int-to-pointer-cast,-w>)
  endif()
  set_target_properties(
    ${module}
    PROPERTIES LIBRARY_OUTPUT_NAME ${name}
               LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/cython/${package}"
               CXX_VISIBILITY_PRESET hidden)
  install(TARGETS ${module} LIBRARY DESTINATION "${package}")
endforeach()
# The kernels are called directly
if(APPLE)
  set(kernels_rpath "@loader_path/lib")
else()
  set(kernels_rpath "\$ORIGIN/lib")
endif()
target_link_libraries(awkward._cpp.kernels PRIVATE awkward-cpu-kernels)
set_target_properties(awkward._cpp.kernels PROPERTIES INSTALL_RPATH "${kernels_rpath}")
if(CMAKE_SYSTEM_NAME MATCHES Emscripten)
  # Pyodide needs it explicitly, as for _ext
  target_link_options(awkward._cpp.kernels PRIVATE "-Wl,-rpath=${kernels_rpath}")
endif()

# The compiled libraries are installed into the awkward._cpp package, which loads them; the Python
# package is added to the wheel by scikit-build-core.
install(
  TARGETS awkward awkward-parent awkward-cpu-kernels _ext
  LIBRARY DESTINATION awkward/_cpp/lib
  RUNTIME DESTINATION awkward/_cpp/lib
  ARCHIVE DESTINATION awkward/_cpp/lib)
