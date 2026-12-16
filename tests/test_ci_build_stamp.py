"""Exercise the unit-test reset steps offline with python3 tests/test_ci_build_stamp.py."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import yaml


ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = Path(".github/workflows")
HELPER = Path("scripts/ci/reset_build.py")
K3 = WORKFLOWS / "unit-tests-riscv-pocl.yml"
LANES = sorted(p.relative_to(ROOT) for p in (ROOT / WORKFLOWS).glob("unit-tests-*.yml")
               if "mali" not in p.name)


class ResetTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.src = Path(tmp.name)
        self.build = self.src / "build"
        self.marker = self.build / "keep"
        for directory in (WORKFLOWS, "scripts/ci", "cmake", "host_math_funcs", "bin", "tests/runtime"):
            (self.src / directory).mkdir(parents=True)
        self.tests = self.src / "tests/runtime/CMakeLists.txt"
        self.tests.touch()
        (self.src / HELPER).write_bytes((ROOT / HELPER).read_bytes())
        (self.src / "scripts/module-env.sh").write_text("module() { :; }\n")
        for name in ("cmake/SpirvToolsExternal.cmake", "host_math_funcs/CMakeLists.txt",
                     "CMakeLists.txt"):
            (self.src / name).write_text('option(FEATURE "feature" OFF)\n')
        # Model both platforms and the complete combined change without staging.
        self.stub("llvm-config", 'echo "$LLVM_DIR"')
        self.stub("find", 'echo "clang $MTIME"')
        self.stub("cmake", 'echo "cmake version $VERSION"')
        self.stub("git", r"""
case "$*" in
    'ls-files --recurse-submodules')
        printf '%s\n' CMakeLists.txt cmake/SpirvToolsExternal.cmake host_math_funcs/CMakeLists.txt tests/runtime/CMakeLists.txt
        if [ "$NEW" = 1 ]; then
            printf '%s\n' scripts/ci/reset_build.py scripts/cross-aarch64/hip-cache-probe.h \
                scripts/cross-aarch64/hip-object-cache.py tests/mali_hip_cache.bash tests/test_ci_build_stamp.py
        fi
        if [ -n "$EXTRA" ]; then echo "$EXTRA"; fi ;;
    'ls-files -z --recurse-submodules -- *CMakeLists.txt *.cmake')
        printf '%s\0' CMakeLists.txt cmake/SpirvToolsExternal.cmake host_math_funcs/CMakeLists.txt tests/runtime/CMakeLists.txt ;;
    'rev-parse HEAD:HIPCC') echo "$HIPCC" ;;
    *) exit 2 ;;
esac""")
        self.env = dict(os.environ, BUILD_ROOT=str(self.build), MTIME="100", SDKROOT="/sdk",
                        LLVM_DIR="/llvm", LLVM_PREFIX="/llvm", EXTRA="", VERSION="4.1",
                        HIPCC="9ac3a0427a683c18c97e65d9c15a01642a10c2da",
                        GITHUB_EVENT_NAME="push", GITHUB_REPOSITORY="CHIP-SPV/chipStar",
                        PATH=f"{self.src}/bin:{Path(sys.executable).parent}:{os.environ['PATH']}")

    def stub(self, name, body):
        path = self.src / "bin" / name
        path.write_text("#!/bin/sh\n" + body + "\n")
        path.chmod(0o755)

    def reset(self, path=K3, *, old=None, edit=None, check=False, **env):
        if old:
            result = subprocess.run(["git", "show", f"{old}:{path}"], cwd=ROOT, text=True,
                                    capture_output=True, env=dict(os.environ, GIT_NO_LAZY_FETCH="1"))
            if result.returncode:
                self.skipTest(f"legacy snapshot {old} unavailable in this checkout")
            data = result.stdout
        else:
            data = (ROOT / path).read_text()
        if edit:
            self.assertIn(edit[0], data)
            data = data.replace(*edit)
        (self.src / path).write_text(data)
        jobs = yaml.safe_load(data)["jobs"]
        script, = (s["run"] for job in jobs.values() for s in job.get("steps", [])
                   if s.get("name", "").startswith("Reset build dir"))
        if check:
            script = next(line for line in script.splitlines() if str(HELPER) in line) + " --check"
        output = subprocess.check_output(["bash", "-ec", script], cwd=self.src, text=True,
                                         env=dict(self.env, NEW="0" if old else "1", **env))
        if check:
            return output
        kept = self.marker.exists()
        self.marker.touch()
        return kept

    def test_workflow_only_edits(self):
        for path in LANES:
            with self.subTest(path=path):
                self.reset(path)
                self.assertTrue(self.reset(path, edit=("scheduler-gate", "other-gate")))
                self.assertTrue(self.reset(path, edit=("scripts/check.py", "scripts/new-check.py")))
                self.assertTrue(self.reset(path, edit=("cmake -S", "# comment\n          cmake -S")))
                self.assertTrue(self.reset(path, EXTRA=".github/workflows/unrelated.yml"))

    def test_migrate_once(self):
        for path in LANES:
            for old in ("a4a8781", "d47bd42"):
                with self.subTest(path=path, old=old):
                    self.reset(path, old=old)
                    stamp = self.build / "stamp"
                    previous = stamp.read_bytes()
                    self.assertTrue(self.reset(path))
                    self.assertNotEqual(stamp.read_bytes(), previous)
                    self.assertTrue(self.reset(path, edit=("scheduler-gate", "other-gate")))

    def test_build_inputs(self):
        for old in ("a4a8781", "d47bd42", None):
            for change in (dict(MTIME="200"), dict(EXTRA="HIP/include/new.h"),
                           dict(EXTRA="scripts/cross-aarch64/other.h"),
                           dict(HIPCC="a" * 40),
                           dict(edit=("INTERGRATED_SPIRV=OFF", "INTERGRATED_SPIRV=ON")),
                           dict(edit=("llvm-23", "llvm-24"))):
                with self.subTest(old=old, change=change):
                    self.reset(old=old)
                    self.assertFalse(self.reset(**change))

    def test_registration_changes(self):
        # #2725 uses CACHE_2722 for a fixture, #2726 adds a shell test and IR.
        for path in LANES:
            with self.subTest(path=path):
                self.tests.write_text("")
                self.reset(path)
                self.tests.write_text('set(CACHE_2722 "${CMAKE_CURRENT_BINARY_DIR}/cache")\n'
                                      'add_test(NAME cold COMMAND tool ${CACHE_2722})\n')
                self.assertTrue(self.reset(path, EXTRA="tests/compiler/new.bash"))
                self.tests.write_text('add_shell_test(new.bash)\n')
                self.assertTrue(self.reset(path, EXTRA="tests/compiler/new.ll"))
                self.tests.write_text("")
                self.assertTrue(self.reset(path))

    def test_test_tree_build_settings(self):
        self.reset()
        for setting in ('option(USE_X\n "description" OFF)', 'option(USE_X\n "description" ON)',
                        'set(X 1 CACHE STRING "x")', 'set(CMAKE_CXX_FLAGS "-g")',
                        'find_program(TOOL clang)'):
            self.tests.write_text(setting + "\n")
            self.assertFalse(self.reset(), setting)
        self.assertFalse(self.reset(EXTRA="tests/runtime/shadow.h"))

    def test_check_is_read_only(self):
        for old in ("a4a8781", "d47bd42"):
            self.reset(old=old)
            stamp = self.build / "stamp"
            previous = stamp.read_bytes()
            self.assertIn(old, self.reset(check=True))
            self.assertIn("reset", self.reset(check=True, MTIME="200").lower())
            self.assertEqual(stamp.read_bytes(), previous)
            self.assertTrue(self.marker.exists())

    def test_check_candidate_from_old_checkout(self):
        helper = (self.src / HELPER).read_text()
        candidate = (ROOT / K3).read_text()

        def check(text):
            return subprocess.check_output(
                [sys.executable, "-B", "-c", helper, str(K3), "/llvm", "--check-stdin"],
                input=text, text=True, cwd=self.src, env=dict(self.env, NEW="0"))

        for old in ("a4a8781", "d47bd42"):
            self.reset(old=old)
            (self.src / HELPER).unlink()
            before = {p: p.read_bytes() for p in self.src.rglob("*") if p.is_file()}
            self.assertIn(old, check(candidate))
            self.assertIn("reset", check(candidate.replace("Release", "Debug")))
            self.assertEqual(before, {p: p.read_bytes() for p in self.src.rglob("*") if p.is_file()})
            (self.src / HELPER).write_text(helper)
            self.assertTrue(self.reset())
            self.assertIn("Reusing", check(candidate))

    def test_ctest_cleanup(self):
        self.reset()
        lane = self.build / "native"
        stale = [lane / "tests/gone/CTestTestfile.cmake", lane / "Testing/Temporary/LastTestsFailed.log"]
        discovered = lane / "catch/Unit_tests.cmake"
        for path in stale + [discovered]:
            path.parent.mkdir(parents=True)
            path.touch()
        self.reset(check=True)
        self.assertTrue(all(path.exists() for path in stale))
        self.assertTrue(self.reset())
        self.assertFalse(any(path.exists() for path in stale))
        self.assertTrue(discovered.exists())

    def test_cmake_sdk_and_variants(self):
        self.reset()
        self.assertFalse(self.reset(VERSION="4.2"))
        self.reset()
        (self.src / "CMakeLists.txt").write_text('option(FEATURE "feature" ON)\n')
        self.assertFalse(self.reset())
        self.assertFalse(self.reset(WORKFLOWS / "unit-tests-x86-pocl.yml"))
        mac = WORKFLOWS / "unit-tests-macos-vulkan.yml"
        self.reset(mac)
        self.assertFalse(self.reset(mac, SDKROOT="/new-sdk"))
        (self.src / "CMakeLists.txt").write_text('option(FEATURE "feature" ON)\nset(X 1)\n')
        self.assertFalse(self.reset(mac, SDKROOT="/new-sdk"))

    def test_setup_and_default_changes(self):
        mac = WORKFLOWS / "unit-tests-macos-pocl.yml"
        self.reset(mac)
        self.assertFalse(self.reset(mac, edit=("module load pocl", "module load pocl-next")))
        intel = WORKFLOWS / "unit-tests-x86-intel.yml"
        self.reset(intel)
        self.assertFalse(self.reset(intel, edit=("llvm/23.0", "llvm/24.0")))
        cmake = self.src / "CMakeLists.txt"
        cmake.write_text('option(FEATURE\n  "feature" OFF)\n')
        self.reset()
        cmake.write_text('option(FEATURE\n  "feature" ON)\n')
        self.assertFalse(self.reset())

    def test_variant_with_reordered_cmake_options(self):
        # The first lane must still count if only the second uses "cmake -S".
        for flag, keep in (("OFF", False), ("OFF", True), ("ON", False)):
            self.assertEqual(self.reset(edit=(
                "cmake -S . -B $B -G Ninja -DCMAKE_BUILD_TYPE=Release",
                f"cmake -DTEST={flag} -S . -B $B -G Ninja -DCMAKE_BUILD_TYPE=Release", 1
            )), keep)

    def test_fork_cannot_consume_or_seed_a_build(self):
        self.reset()
        event = self.src / "event.json"
        for owner, keep in (("CHIP-SPV", True), ("fork", False), ("CHIP-SPV", False)):
            repo = {"full_name": owner + "/chipStar"}
            event.write_text(json.dumps({"pull_request": {"head": {"repo": repo}}}))
            self.assertEqual(self.reset(GITHUB_EVENT_NAME="pull_request",
                                        GITHUB_EVENT_PATH=str(event)), keep)


if __name__ == "__main__":
    unittest.main()
