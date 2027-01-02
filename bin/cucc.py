#!/usr/bin/env python3
#=============================================================================
#
#   Copyright (c) 2023 chipStar developers
#
#   Permission is hereby granted, free of charge, to any person
#   obtaining a copy of this software and associated documentation
#   files (the "Software"), to deal in the Software without
#   restriction, including without limitation the rights to use, copy,
#   modify, merge, publish, distribute, sublicense, and/or sell copies
#   of the Software, and to permit persons to whom the Software is
#   furnished to do so, subject to the following conditions:
#
#   The above copyright notice and this permission notice shall be
#   included in all copies or substantial portions of the Software.
#
#   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
#   EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
#   MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
#   NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT
#   HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
#   WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
#   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
#   DEALINGS IN THE SOFTWARE.
#
#=============================================================================
"""Compiler wrapper aiming to be a drop-in replacement for nvcc."""
# Enable v3.9+ type annotations in older versions (down to 3.7).
import argparse
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from shlex import quote
from typing import List, Set, Optional

# If true, we change the behavior of this tool so that the CMake
# considers this tool to be NVvidia's nvcc. This allows us to compile
# CUDA code in CMake without find_package().
# TODO: Add an option or env-var for controlling the value of this.
MASQUERADE_AS_NVCC = True
NVCC_VERSION = "12.5.40"
DEFAULT_VERSION_BANNER = f"""\
nvcc: NVIDIA (R) Cuda compiler driver
Cuda compilation tools, release {NVCC_VERSION.rsplit('.', 1)[0]}, V{NVCC_VERSION}"""
DEFAULT_COMPUTE_CAPABILITY = 80

def error_exit(msg : str):
    """Print an error message to stderr and then exit with an error.
    """
    print("error: " + msg, file=sys.stderr)
    sys.exit(1)

def warn(msg : str):
    """Print an warning message to stderr.
    """
    print("warning: " + msg, file=sys.stderr)

class IgnoredOption(argparse.Action):
    """An action that ignores the option and gives a warning about it.
    """
    def __init__(self, option_strings, dest, quiet=False, **kwargs):
        super().__init__(option_strings, dest, **kwargs)
        self.quiet = quiet

    def __call__(self, parser, namespace, values, option_string=None):
        if not self.quiet:
            warn(f"Ignored option '{self.option_strings[-1]}'")

def prepare_argparser() -> argparse.ArgumentParser:
    """Prepares argument parser intended for parse_known_args()

    Here we define options we want to capture and act upon - for
    example, translate NVCC specific options to corresponding one in
    hipcc, filter out options, raise errors or warnings on unsupported
    options, etc.

    Unknown arguments are passed to hipcc.
    """
    parser = argparse.ArgumentParser(
        description=("CUDA compiler driver for chipStar and a drop-in "
                     + "replacement for nvcc."))

    # --expt-relaxed-constexpr (-expt-relaxed-constexpr)
    # Experimental flag: Allow host code to invoke ``__device__
    # constexpr`` functions, and device code to invoke ``__host__
    # constexpr`` functions.
    # [NVCC v12.2 4.2.7.7]
    #
    # In HIP constexpr functions can be called from __device__ and
    # __host__ code. Not sure if this option means to allow:
    #   * __device__ -> __host__ constexpr calls and
    #   * __host__ -> __device__ constexpr calls.
    parser.add_argument("-expt-relaxed-constexpr", "--expt-relaxed-constexpr",
                        action='store_true')

    # "Allow __host__, __device__ annotations in lambda declarations."
    # [NVCC v12.2 4.2.3.21]
    # HIP allows this intrinsically so this will be ignored silently.
    parser.add_argument("-extended-lambda", "--extended-lambda",
                        action='store_true')

    # nvcc allows -std=c++ mixed with C files which in case the option is
    # ineffective for C files.
    parser.add_argument(
        '-std', '--std',
        choices=['c++03', 'c++11', 'c++14', 'c++17', 'c++20', 'c++23'],
        help="Specify language standard for CUDA and C++ inputs.")

    # The nvcc differs from clang, hipcc and other compilers by that the
    # option applies globally and only the last option is considered.
    parser.add_argument('-x', '--x', choices=['c', 'c++', 'cu'],
                        help="Specify language of the input files")

    parser.add_argument("-default-stream", "--default-stream",
                        choices=['legacy', 'null', 'per-thread'])

    parser.add_argument("--version", action='store_true')
    parser.add_argument("-v", "--verbose", action='store_true')

    # TODO: define __CUDA_ARCH__ and __CUDA_ARCH_LIST__ based on
    #       '-arch' values.
    parser.add_argument("-arch", action=IgnoredOption, quiet=True)
    # TODO: handle -fmad. Investigate what is the nvcc's default for this too.
    parser.add_argument('-fmad', '--fmad', choices=['true', 'false'],
                        action=IgnoredOption)
    parser.add_argument("-maxrregcount", "--maxrregcount",
                        action=IgnoredOption, help="Ignored option.")
    parser.add_argument("--keep", nargs=0, action=IgnoredOption, quiet=True)
    parser.add_argument("--keep-dir", action=IgnoredOption, quiet=True)
    parser.add_argument("--generate-code", action=IgnoredOption, quiet=True)
    parser.add_argument("-G", "--device-debug", nargs=0, action=IgnoredOption,
                        help="Generate debug information for device code.")
    # "The compiler has an option (-use_fast_math) that forces each
    # function in Table 9 to compile to its intrinsic counterpart. "
    # [CUDA PM v12.2 13.2].
    #
    # CUDA intrinsics have defined numerical accuracy. This means -ffast-math
    # is potentially more relaxed than --use_fast_math so we may not use it.
    parser.add_argument("-use_fast_math", "--use_fast_math",
                        nargs=0, action=IgnoredOption)
    parser.add_argument("-gencode", "--gencode",
                        nargs="?", action=IgnoredOption, quiet=True)

    # Add new arguments for relocatable device code and device compilation
    parser.add_argument("--relocatable-device-code", choices=['true', 'false'])
    parser.add_argument("-rdc", choices=['true', 'false'])
    parser.add_argument("--device-c", action='store_true')
    parser.add_argument("-dc", action='store_true')
    parser.add_argument("-dlink", "--device-link", action='store_true')

    return parser

def get_hip_path() -> str:
    """Get HIP path
    cucc resides in <instal_dir/build_dir>/../bin
    so HIP path is always one level up.
    """
    import os
    path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return path

def get_hipcc() -> str:
    """Get path to hipcc executable
    """
    return get_hip_path() + "/bin/hipcc"

def get_cuda_include_dir() -> str:
    """Return include directory for chipStar's CUDA headers.
    """
    return get_hip_path() + "/include/cuspv"

def get_cuda_library_dir() -> str:
    """Return directory for chipStar's CUDA libraries.
    """
    return get_hip_path() + "/lib"

def determine_input_languages(arg_list: List[str], xmode: Optional[str] = None) -> Set[str]:
    """Determine input language modes from the argument list

    The 'xmode' specifies value of the last '-x' option if it was specified.
    returns a set of languages (c, c++ and cu) involved.
    """

    # '-x' applies globally - unlike in other compilers usually.
    if xmode is not None:
        return {xmode}

    # Scan over arguments and look for file extensions for determining
    # input languages. This may give incorrect answer if unknown
    # options with values are involved ('-opt-with-value silly.cu').
    modes : set = set()
    for arg in arg_list:
        if len(modes) == 3: # All supported languages are present.
            break

        if arg.startswith("-"):
            continue # An option, skip it.

        _, ext = os.path.splitext(arg)

        if not ext: # Perhaps, a value for an unknown option.
            continue

        if ext == ".c":
            modes.add('c')
        elif ext == ".cu":
            modes.add('cuda')
        elif ext in {'.cpp', '.cc'}:
            modes.add('c++')

    return modes

def expand_xcompiler_options(value: str) -> List[str]:
    """Expand nvcc's -Xcompiler value into individual host options.

    nvcc -Xcompiler behavior:
      -Xcompiler -Wall                       -> ["-Wall"]
      -Xcompiler "-Wall","-Werror"           -> ["-Wall", "-Werror"]
      -Xcompiler \"-Wl,--no-as-needed\"      -> ["-Wl,--no-as-needed"]
    """
    try:
        lexer = shlex.shlex(value, posix=True)
        lexer.whitespace_split = True # Split on separators only, not wordchars.
        lexer.whitespace = ","        # The comma is the sole separator.
        lexer.commenters = ""         # '#' has no special meaning here.
        opts = [opt.strip() for opt in lexer if opt.strip()]
    except ValueError as err:
        # Malformed value (unbalanced quote): pass it through as is.
        warn(f"could not parse -Xcompiler value '{value}': {err}")
        opts = [value]
    return opts


def expand_options_file(path: str) -> List[str]:
    """Expand nvcc's --options-file value into individual options.

    The file holds one option per line, with an option and its argument
    separated by spaces. Blank lines are skipped and '#' starts a comment,
    as in nvcc.
    """
    try:
        with open(path) as stream:
            lines = stream.readlines()
    except OSError as err:
        error_exit(f"could not read options file '{path}': {err}")

    opts : List[str] = []
    for line in lines:
        try:
            opts.extend(shlex.split(line, comments=True))
        except ValueError as err:
            error_exit(f"could not parse options file '{path}': {err}")
    return opts


def drop_ignored_nvcc_options(argv: List[str]) -> List[str]:
    """Drop -prec-div/-prec-sqrt/-Xptxas options (and values) before argparse sees them.

    As argparse options they would break abbreviations such as -p, and
    argparse would take the '-v' of '-Xptxas -v' as --verbose.
    """
    out = []
    args_iter = iter(argv)
    for arg in args_iter:
        name = arg.split("=", 1)[0]
        has_value = "=" in arg
        if name in ("-Xptxas", "--ptxas-options"):
            if not has_value:
                next(args_iter, None)
        elif name in ("-prec-div", "--prec-div", "-prec-sqrt", "--prec-sqrt"):
            warn(f"Ignored option '{name}'")
            if not has_value:
                # Peek: only consume a following true/false.
                nxt = next(args_iter, None)
                if nxt not in ("true", "false") and nxt is not None:
                    out.append(nxt)
        else:
            out.append(arg)
    return out


def filter_args_for_hipcc(arg_list: List[str]) -> List[str]:
    """Filter out arguments on the way to hipcc.
    """
    filtered = []
    i = 0
    while i < len(arg_list):
        arg = arg_list[i]
        i += 1

        if arg == "--threads":
            if i < len(arg_list):
                i += 1
                continue
            # Without a value it is not the --threads we handle; pass it on.

        if arg.startswith("-ftz=") or arg.startswith("--ftz="):
            continue

        # nvcc uses -ccbin (aliased --compiler-bindir) to select the host
        # compiler. chipStar compiles host code with clang through hipcc, so
        # the path is not needed - drop it along with its value.
        if arg == "-ccbin" or arg == "--compiler-bindir":
            if i < len(arg_list):
                i += 1
            continue
        if arg.startswith("-ccbin=") or arg.startswith("--compiler-bindir="):
            continue
        if arg == "-forward-unknown-to-host-compiler":
            continue

        # -Xcompiler takes the next token as its value. That value may be a
        # single option or a comma-separated list of host options; expand it
        # into individual flags instead of passing it through verbatim.
        if arg == "-Xcompiler":
            if i < len(arg_list):
                filtered.extend(expand_xcompiler_options(arg_list[i]))
                i += 1
            continue
        if arg.startswith("-Xcompiler="):
            filtered.extend(expand_xcompiler_options(arg[len("-Xcompiler="):]))
            continue

        filtered.append(arg)

    return filtered

def new_driver_device_link(inputs: List[str], output: str) -> int:
    """Copy clang-linker-wrapper's kernel registration object to output.
    """
    with tempfile.TemporaryDirectory() as tmp:
        wrapper = os.path.join(tmp, 'wrapper.o')
        env = dict(os.environ, CUCC_DLINK_CAPTURE=wrapper)
        rc = subprocess.run([get_hipcc(), '-fgpu-rdc',
                             '-fuse-ld=' + os.path.realpath(__file__)]
                            + inputs + ['-o', os.path.join(tmp, 'x')],
                            env=env).returncode
        if rc != 0:
            return rc
        if not os.path.exists(wrapper):
            error_exit('-dlink: clang-linker-wrapper produced no '
                       'registration object')
        shutil.copy(wrapper, output)
    return 0

def capture_wrapper_object(capture: str, argv: List[str]) -> int:
    """Act as the host linker: save the first linker-wrapper object seen.
    """
    args: List[str] = []
    for a in argv:
        if a.startswith('@'):
            with open(a[1:]) as f:
                args.extend(shlex.split(f.read()))
        else:
            args.append(a)
    for a in args:
        base = os.path.basename(a)
        if '.image.wrapper' in base and base.endswith('.o'):
            shutil.copy(a, capture)
            return 0
    return 1

def device_link(args: List[str]) -> int:
    """Device-link the .o/.a inputs into an object defining their fatbin symbols.
    """
    args = filter_args_for_hipcc(args)
    output = args[args.index('-o') + 1]
    inputs = [a for a in args if not a.startswith('-') and
              a.endswith(('.o', '.a')) and a != output]
    nm = subprocess.run(['nm'] + inputs, capture_output=True, text=True)
    if nm.returncode != 0:
        error_exit('nm failed: ' + nm.stderr)
    cuids = {l.split()[-1][len('__hip_cuid_'):] for l in nm.stdout.splitlines()
             if ' __hip_cuid_' in l}
    with tempfile.TemporaryDirectory() as tmp:
        fatbin = os.path.join(tmp, 'dev.hipfb')
        rc = subprocess.run([get_hipcc(), '-fgpu-rdc', '--cuda-device-only']
                            + inputs + ['-o', fatbin]).returncode
        if rc != 0:
            return rc
        if not os.path.exists(fatbin):
            return new_driver_device_link(inputs, output)
        # Define the symbols that -fgpu-rdc host objects leave undefined.
        asm = ('.section .hip_fatbin,"a",@progbits\n.p2align 12\n'
               f'__hip_fatbin:\n.incbin "{fatbin}"\n'
               '.section .hip_gpubin_handle,"aw"\n.p2align 3\n'
               '__hip_gpubin_handle:\n.zero 8\n')
        for c in sorted(cuids):
            for sym in ('fatbin', 'gpubin_handle'):
                asm += (f'.globl __hip_{sym}_{c}\n.protected __hip_{sym}_{c}\n'
                        f'.set __hip_{sym}_{c},__hip_{sym}\n')
        asm += '.section .note.GNU-stack,"",@progbits\n'
        asm_file = os.path.join(tmp, 'dev.s')
        with open(asm_file, 'w') as f:
            f.write(asm)
        return subprocess.run([get_hipcc(), '-c', '-x', 'assembler', asm_file,
                               '-o', output]).returncode

def has_rdc_object(args: List[str]) -> bool:
    """Tell whether an input .o/.a holds relocatable device code.
    """
    inputs = [a for a in args if not a.startswith('-') and
              a.endswith(('.o', '.a'))]
    if not inputs:
        return False
    out = ''
    for cmd in (['nm'], ['readelf', '-SW']):
        try:
            out += subprocess.run(cmd + inputs, capture_output=True,
                                  text=True).stdout
        except OSError: # Tool not installed: no marker from it.
            pass
    # Undefined __hip_fatbin_<cuid> (old driver) or .llvm.offloading (new).
    return ' U __hip_fatbin_' in out or '.llvm.offloading' in out

def main():
    """Driver implementation.
    """
    capture = os.environ.get('CUCC_DLINK_CAPTURE')
    if capture:
        sys.exit(capture_wrapper_object(capture, sys.argv[1:]))

    if os.environ.get('CHIP_CUCC_VERBOSE') == "1":
        print(f"cucc args: {' '.join(map(quote, sys.argv))}",
              file=sys.stderr)

    # An options file is equivalent to its contents on the command line.
    argv: List[str] = []
    args_iter = iter(sys.argv[1:])
    for arg in args_iter:
        if arg == "--options-file":
            argv.extend(expand_options_file(next(args_iter, "")))
        elif arg.startswith("--options-file="):
            argv.extend(expand_options_file(arg[len("--options-file="):]))
        else:
            argv.append(arg)

    # argparse would read -g as an abbreviation of -gencode; clang takes --debug as -g.
    argv = ["--debug" if arg == "-g" else arg for arg in argv]
    argv = drop_ignored_nvcc_options(argv)
    known_args, other_args = prepare_argparser().parse_known_args(argv)

    if known_args.default_stream == "per-thread":
        error_exit("per-thread stream function is not implemented.")

    if known_args.device_link:
        sys.exit(device_link(other_args))

    languages = determine_input_languages(other_args, known_args.x)

    hipcc_args = [get_hipcc(), "-isystem", get_cuda_include_dir()]
    hipcc_args.append("-include")
    hipcc_args.append(get_cuda_include_dir()+"/cuda_runtime.h")

    hipcc_args.append("-D__NVCC__")

    # This tells our CUDA/HIP headers to adjust their code for CUDA compilation.
    hipcc_args.append("-D__CHIP_CUDA_COMPATIBILITY__")

    # Handle -std option. It should be ineffective for C inputs (nvcc
    # behavior).  NOTE: this does not behave correctly for mixed C and
    # C/CUDA input cases currently.
    if known_args.std is not None and languages != {'c'}:
        hipcc_args.append("-std=" + known_args.std)

    # Only the last -x option applies and is applied globally so place
    # it before any file argument.
    if known_args.x is not None:
        if known_args.x == 'cu':
            hipcc_args.extend(["-x", "hip"])
        else:
            hipcc_args.extend(["-x", known_args.x])

    if known_args.version:
        alt_version_str = os.environ.get('CUCC_VERSION_STRING')
        if MASQUERADE_AS_NVCC:
            print(alt_version_str if alt_version_str
                  else DEFAULT_VERSION_BANNER)
            sys.exit(0)
        else:
            hipcc_args.append("--version")

    if known_args.verbose:
        if MASQUERADE_AS_NVCC:
            # Mimic nvcc partially that makes our compiler to look
            # like nvcc for CMake for the needed parts.

            print(f"#$ PATH={os.environ.get('PATH')}")

            # CMake infers CMAKE_CUDA_COMPILER_TOOLKIT_ROOT from this line.
            print(f"#$ TOP={get_hip_path()}")

            # CMake fills CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES from this.
            print(f'#$ INCLUDES="-I{get_cuda_include_dir()}" '
                  f'"-I{get_hip_path()}/include"')

            # CMake parses the default architecture from '-arch compute_NN'.
            print(f"#$ nvlink -arch compute_{DEFAULT_COMPUTE_CAPABILITY}")

            # Contents of the LIBRARIES variable is used by CMake for locating
            # a 'link line'.
            print(f"#$ LIBRARIES= -L{get_cuda_library_dir()}")

            # The 'link line': CMake uses its first word as the link launcher.
            print(f"#$ {get_hipcc()} -L{get_cuda_library_dir()} -lCHIP")

            # --verbose option is not propagated so CMake does not get
            # confused by the extra output from the hipcc.
        else:
            hipcc_args.append("-v")

    # Handle relocatable device code and device compilation flags. Like nvcc,
    # a link of only objects with -dc code device-links implicitly.
    linking = (not languages and has_rdc_object(other_args) and
               not {"-c", "--compile", "-E", "-S", "-M", "-MM",
                    "-fsyntax-only"} & set(other_args))
    if (known_args.relocatable_device_code == 'true' or
        known_args.rdc == 'true' or
        known_args.device_c or
        known_args.dc or
        (linking and 'false' not in (known_args.rdc,
                                     known_args.relocatable_device_code))):
            hipcc_args.append("-fgpu-rdc")
    
    if known_args.device_c or known_args.dc or "-dc" in other_args or "--device-c" in other_args:
        hipcc_args.append("-c")

    # Host objects must link into PIE executables (system g++ defaults to PIE).
    hipcc_args.append("-fPIE")

    if other_args is not None:
        hipcc_args.extend(filter_args_for_hipcc(other_args))

    if os.environ.get('CHIP_CUCC_VERBOSE') == "1":
        print(f"Executing: {' '.join(map(quote, hipcc_args))}",
              file=sys.stderr)

    result = subprocess.run(hipcc_args, check=False, shell=False)
    sys.exit(result.returncode)

if __name__ == '__main__':
    warn("cucc is a work-in-progress."
         + " It is incomplete and may behave incorrectly."
         + "\nPlease, report issues at "
         + "https://github.com/CHIP-SPV/chipStar/issues.")
    main()
