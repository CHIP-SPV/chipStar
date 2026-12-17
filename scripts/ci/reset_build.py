"""Invalidate the runner's persistent Ninja trees only for build inputs."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import yaml


# Both legacy snapshots used this gitlink. Their stamps included paths inside
# HIPCC but could miss a change to the driver at the same paths.
LEGACY_HIPCC = "9ac3a0427a683c18c97e65d9c15a01642a10c2da"

# These paths arrive together with the stamp change. None is an input to
# these native builds. Exclude only the exact paths, including the cross-only
# probe header, so an old checkout and the combined checkout agree.
CI_ONLY_PATHS = {
    b"scripts/ci/reset_build.py",
    b"scripts/cross-aarch64/hip-cache-probe.h",
    b"scripts/cross-aarch64/hip-object-cache.py",
    b"tests/mali_hip_cache.bash",
    b"tests/test_ci_build_stamp.py",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def build_config(workflow):
    # PyYAML is already required by manage_known_failures.py. Keep flags like
    # ON and OFF as strings. Test steps, gates, names and timeouts are irrelevant.
    doc = yaml.load(workflow, Loader=yaml.BaseLoader)
    job, = (j for j in doc["jobs"].values() if "BUILD_ROOT" in j.get("env", {}))
    steps = []
    has_build = False
    for step in job["steps"]:
        run = "\n".join(line for line in step.get("run", "").splitlines()
                        if line.strip() and not line.lstrip().startswith("#"))
        # Include the complete build scripts (both producers) and steps that
        # export their environment. The Vulkan test steps only refresh test lists.
        if re.search(r"^\s*(cmake|ninja)\s", run, re.M):
            has_build = True
        elif "GITHUB_ENV" not in run and "GITHUB_PATH" not in run:
            continue
        steps.append([run, step.get("env"), step.get("shell"), step.get("working-directory")])
    if not has_build:
        sys.exit("Missing build step")
    return json.dumps([doc.get("env"), doc.get("defaults"), job["env"],
                       job.get("defaults"), steps], sort_keys=True).encode()


def cmake_inputs(sources):
    # CMake regenerates test registrations on every configure. Keep the
    # commands that seed its cache or change build flags, including multiline
    # defaults. CACHE_2722 and CHIP_MODULE_CACHE_DIR are just test variables.
    for path, data in sources:
        if not path.startswith("tests/"):
            yield data
            continue
        for name, args in re.findall(rb"(?ms)^[ \t]*(\w+)\s*\((.*?)\)[ \t]*(?=#|\r?$)", data):
            name = name.lower()
            if name in (b"set", b"unset", b"set_property"):
                if not re.search(rb"\bCACHE\b|^\s*(CMAKE_|HIPCC|LLVM_|\w*FLAGS)", args):
                    continue
            elif not re.fullmatch(rb"option|cmake_dependent_option|find_\w+|add_definitions|"
                                  rb"(add|target)_(compile|link)_(options|definitions)", name):
                continue
            yield os.fsencode(path) + b"\0" + name + b"\0" + args


def legacy_stamps(path, workflow, tools, files, cmake):
    # Replay the exact a4a8781 and d47bd42 byte streams, even on depth-1
    # checkouts. Undo only this patch's reset call and the scheduler gate.
    # All build commands and settings stay in the comparison.
    mac = "macos" in path.name
    vulkan = "vulkan" in path.name
    llvm = "$LLVM_PREFIX" if vulkan or "rusticl" in path.name else "$LLVM_DIR"
    fmt = "-exec stat -f '%N %m' {} + | sort; echo $SDKROOT" if mac else r"-printf '%P %T@\n' | sort"
    sha = "shasum -a 256" if mac else "sha256sum"
    extra = "" if vulkan else " cmake/SpirvToolsExternal.cmake host_math_funcs/CMakeLists.txt"
    grep = "" if vulkan else r" | grep -E 'option\(|CACHE|find_'"
    original = rf"""STAMP=$(set -eo pipefail; {{ find -L {llvm}/bin {llvm}/lib -maxdepth 1 -type f {fmt}; cat {path}{extra}
            git ls-files --recurse-submodules | grep -vE '\.(c|cc|cpp|cxx|hip|cu|md|rst)$'
            git ls-files -z --recurse-submodules -- '*CMakeLists.txt' '*.cmake' | xargs -0 cat{grep}; }} | {sha})
          [ "$(cat $BUILD_ROOT/stamp 2>/dev/null)" = "$STAMP" ] || rm -rf $BUILD_ROOT
          mkdir -p $BUILD_ROOT && echo "$STAMP" > $BUILD_ROOT/stamp"""
    gated = workflow.replace(f'python3 scripts/ci/reset_build.py {path} "{llvm}"', original)
    # Main predates scheduler-gate. Its build job had just the draft check.
    main = re.sub(r"^  scheduler-gate:\n(?:    .*\n)+\n  (\S+:)\n"
                  r"    needs: scheduler-gate\n    if: >-\n(?:      .*\n)+",
                  r"  \1" + "\n    if: ${{ !github.event.pull_request.draft }}\n", gated, flags=re.M)
    if not vulkan:
        cmake = subprocess.check_output(["grep", "-E", r"option\(|CACHE|find_"], input=cmake)
    tail = b"".join(Path(f).read_bytes() for f in extra.split()) + b"".join(files) + cmake
    return {digest(tools + old.encode() + tail) + "  -": label for old, label in
            ((gated, "a4a8781 (#2739)"), (main, "d47bd42 (also #2741)"))}


def main(path, llvm, check, *, check_stdin=False):
    root = Path(os.environ["BUILD_ROOT"])
    if not root.is_absolute() or root == root.parent or root.is_symlink() or not llvm:
        sys.exit("Invalid build root or LLVM prefix")
    workflow = sys.stdin.read() if check_stdin else path.read_text()
    mac = "macos" in path.name
    fmt = ["-exec", "stat", "-f", "%N %m", "{}", "+"] if mac else ["-printf", r"%P %T@\n"]
    tools = subprocess.check_output(["find", "-L", llvm + "/bin", llvm + "/lib",
                                     "-maxdepth", "1", "-type", "f", *fmt])
    tools = subprocess.check_output(["sort"], input=tools)
    if mac:
        tools += (os.environ["SDKROOT"] + "\n").encode()

    # Keep the original recursive path inventory for migration. New stamps
    # still detect shadowing headers, but skip workflow and test inputs.
    names = subprocess.check_output(["git", "ls-files", "--recurse-submodules"])
    files = [f for f in names.splitlines(keepends=True)
             if f.rstrip(b"\n") not in CI_ONLY_PATHS
             and not re.search(rb"\.(c|cc|cpp|cxx|hip|cu|md|rst)$", f)]
    paths = subprocess.check_output(["git", "ls-files", "-z", "--recurse-submodules",
                                     "--", "*CMakeLists.txt", "*.cmake"])
    sources = [(p, Path(p).read_bytes()) for p in os.fsdecode(paths).split("\0") if p]
    hipcc = subprocess.check_output(["git", "rev-parse", "HEAD:HIPCC"], text=True).strip()
    inputs = {
        "workflow": digest(path.name.encode() + build_config(workflow)),
        "toolchain": digest(llvm.encode() + b"\0" + tools),
        "hipcc": hipcc,
        "cmake-version": digest(subprocess.check_output(["cmake", "--version"])),
        "paths": digest(b"".join(f for f in files if not f.startswith(b".github/workflows/")
                                 and not re.match(rb"tests/.*(CMakeLists\.txt|\.(bash|sh|ll|py|cmake))$", f))),
        "cmake": digest(b"\0".join(cmake_inputs(sources))),
    }

    # A fork must neither consume a persistent build nor leave a reusable stamp.
    trusted = True
    if os.getenv("GITHUB_EVENT_NAME") == "pull_request":
        event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
        head = event["pull_request"]["head"]["repo"]
        trusted = head and head["full_name"] == os.environ["GITHUB_REPOSITORY"]

    stamp = root / "stamp"
    previous = stamp.read_text(errors="replace").strip() if trusted and stamp.is_file() else ""
    current = json.dumps(inputs, sort_keys=True)
    legacy = None
    if hipcc == LEGACY_HIPCC and re.fullmatch(r"[a-f0-9]{64}  -", previous):
        cmake = b"".join(data for _, data in sources)
        legacy = legacy_stamps(path, workflow, tools, files, cmake).get(previous)
    if previous == current:
        print("Reusing incremental build")
    elif legacy:
        print(f"Matching legacy stamp {legacy}, compatible for migration")
    else:
        try:
            old = json.loads(previous)
        except ValueError:
            old = None
        reason = "missing or incompatible stamp"
        if isinstance(old, dict):
            reason = "changed " + ", ".join(k for k in inputs if inputs[k] != old.get(k))
        print(f"Build reset required for {root} ({reason})")
    if check or check_stdin:
        return
    if previous != current and not legacy:
        if root.exists():
            shutil.rmtree(root)
        root.mkdir(parents=True)
    else:
        # Drop orphaned registrations. CMake recreates active manifests on
        # configure, while Catch discovery outputs would require a relink.
        for lane in ("build", "native", "translator"):
            for manifest in (root / lane / "tests").rglob("CTestTestfile.cmake"):
                manifest.unlink()
            for log in (root / lane / "Testing/Temporary").glob("Last*.log"):
                log.unlink()
    if trusted and previous != current:
        stamp.write_text(current + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workflow", type=Path)
    parser.add_argument("llvm")
    parser.add_argument("--check", action="store_true", help="report the decision without making changes")
    parser.add_argument("--check-stdin", action="store_true",
                        help="read candidate workflow text from stdin and report without making changes")
    args = parser.parse_args()
    main(args.workflow, args.llvm, args.check, check_stdin=args.check_stdin)
