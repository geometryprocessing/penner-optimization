# Getting started

Penner is a C++ library with a Python module (`penner`) and command line tools. Both run the same
code: each tool is also a Python function, `penner.tools.<tool>(**options)`, with the tool's long
option names as keyword arguments, and writes the same files.

1. **[Installation](installation.md)**: build with CMake, or install the module and the tools
   with pip. For cross field generation, and so for the tutorials, turn on `PENNER_WITH_GPL`.
2. **[First run](first-run.md)**: parametrize a mesh of the repository, in Python or on the
   command line, and look at the result.
3. **[Files](files.md)**: what the tools read and write.
4. **[Troubleshooting](troubleshooting.md)**: known pitfalls.

Then the [tutorials](../tutorials/index.md) go through the two main pipelines, and the
[concepts](../concepts/index.md) explain what they compute.
