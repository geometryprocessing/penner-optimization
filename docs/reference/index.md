# Reference

| Page | Contents | Generated from |
|---|---|---|
| [Tools](tools.md) | Every option of `generate_field`, `parametrize_seamless`, `generate_aligned_field` and `parameterize_aligned`, on the command line and in Python, with its default. | `include/tools/tools/tools.h`, `apps/tools_cli.h` |
| [Python API](../python-api.md) | `penner.tools`, `penner.features`, and the in-memory pipelines. | |
| [Python functions](python-functions.md) | Every function and class of the `penner` module, by module, with the build options each needs. | `src/*/pybind.cpp` |
| [C++ API](cpp.md) | The library's classes and functions (Doxygen). | `include/`, `src/cid` |

The tools and Python functions pages are generated from the code on every build of this site
(`docs/tools/gen_reference.py`), so they follow it; `python docs/tools/gen_reference.py --check`
checks that every field of the tools' options structs is a command line option of the same long
name and a keyword of `penner.tools`.

`--help` prints a tool's options, and `help(penner.<name>)` a function's signature.
