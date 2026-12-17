"""Offline checks. Set MALI_ARCHIVE to the pinned image.tar.zst for the SDK test."""

import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest

import yaml


ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "scripts/ci/hosted-pocl"


class HostedPocl(unittest.TestCase):
    def test_pocl_configuration(self):
        # Exercise GNUInstallDirs' special handling of /opt without installing anything.
        recipe = (TOOLS / "provision.sh").read_text()
        configure = recipe[recipe.index("cmake -S pocl "):recipe.index("ninja -C pocl-build")]
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp, "pocl")
            src.mkdir()
            (src / "CMakeLists.txt").write_text("""
cmake_minimum_required(VERSION 3.20)
project(probe NONE)
include(GNUInstallDirs)
if(NOT HOST_LLVM_SPIRV STREQUAL "$ENV{reader}/bin/llvm-spirv" OR
   NOT HOST_SPIRV_LINK STREQUAL "$ENV{reader}/bin/spirv-link" OR
   NOT LLVM_SPIRV_INCLUDEDIR STREQUAL "$ENV{reader}/include/LLVMSPIRVLib" OR
   NOT LLVM_SPIRV_LIB STREQUAL "$ENV{reader}/lib/libLLVMSPIRVLib.a")
  message(FATAL_ERROR "Incorrect PoCL 7.2 SPIR-V tool, header or library paths")
endif()
message(STATUS "POCL_INSTALL_ICD_VENDORDIR: ${CMAKE_INSTALL_FULL_SYSCONFDIR}/OpenCL/vendors")
message(STATUS "HOST_CPU_ENABLE_SPIRV: $ENV{IL}")
""")
            for il in ("ON", "OFF"):
                result = subprocess.run(["bash", "-euc", "set -o pipefail\n" + configure],
                                        cwd=tmp, capture_output=True, text=True,
                                        env=dict(os.environ, prefix="/opt/chipstar-pocl",
                                                 reader="/opt/chipstar-pocl/llvm21", IL=il))
                self.assertIn("POCL_INSTALL_ICD_VENDORDIR: /opt/chipstar-pocl/pocl/etc/OpenCL/vendors",
                              result.stdout, result.stderr)
                self.assertEqual(result.returncode == 0, il == "ON", result.stderr)

    def test_noble_openmp_packages(self):
        # Noble's llvm-toolchain-21 index versions only the development package name.
        recipe = (TOOLS / "provision.sh").read_text()
        command, = (line for line in recipe.splitlines()
                    if line.startswith("apt-get download ") and "libomp" in line)
        self.assertCountEqual(shlex.split(command)[2:], ["libomp-21-dev=$version", "libomp5=$version"])

    def test_workflow(self):
        workflow = yaml.load((ROOT / ".github/workflows/hosted-pocl-toolchain.yml").read_text(),
                             Loader=yaml.BaseLoader)
        self.assertEqual(set(workflow["on"]), {"push", "workflow_dispatch"})
        self.assertEqual(workflow["on"]["push"], {"branches": ["ci/hosted-pocl-toolchain"]})
        self.assertEqual(workflow["permissions"], {"contents": "read", "actions": "read"})
        job, = workflow["jobs"].values()
        self.assertEqual(job["runs-on"], "ubuntu-24.04")
        self.assertNotIn("permissions", job)
        steps = job["steps"]
        for step in steps:
            if "run" in step:
                subprocess.run(["bash", "-n"], input=step["run"], text=True, check=True)
            if "uses" in step:
                self.assertRegex(step["uses"], r"^actions/[a-z-]+@[0-9a-f]{40}$")
        for script in TOOLS.glob("*.sh"):
            subprocess.run(["bash", "-n", script], check=True)
        upload, = (s for s in steps if s.get("uses", "").startswith("actions/upload-artifact@"))
        self.assertEqual(upload["with"]["name"], "pocl-toolchain-llvm23-pocl72-v1")
        self.assertEqual(upload["with"]["path"], "pocl-toolchain.tar.zst")
        self.assertNotIn("if", upload)
        smoke, = (s for s in steps[:steps.index(upload)] if "smoke.sh" in s.get("run", ""))
        self.assertNotIn("continue-on-error", smoke)
        self.assertIn('bash "$prefix/install.sh"', smoke["run"])
        self.assertIn('source "$prefix/env.sh"', smoke["run"])

    def test_build_refuses_a_non_hosted_machine(self):
        result = subprocess.run(["/bin/bash", TOOLS / "provision.sh"],
                                env={"RUNNER_ENVIRONMENT": "self-hosted", "PATH": "/nonexistent"},
                                capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Requires a disposable GitHub-hosted x64 runner", result.stderr)

    def test_consumer_environment(self):
        subprocess.run(["bash", "-euc", """
            unset LD_LIBRARY_PATH
            source "$1"
            test "$LLVM_DIR" = /opt/chipstar-pocl/llvm
            test "${PATH%%:*}" = "$LLVM_DIR/bin"
            test "$OCL_ICD_VENDORS" = /opt/chipstar-pocl/pocl/etc/OpenCL/vendors
            test "$LD_LIBRARY_PATH" = "$LLVM_DIR/lib:/opt/chipstar-pocl/pocl/lib"
        """, "test", TOOLS / "env.sh"], check=True)

    def test_corrupt_mali_input_is_rejected_before_extraction(self):
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp) / "image.tar.zst"
            image.write_bytes(b"corrupt")
            result = subprocess.run(["bash", TOOLS / "extract-llvm.sh", image, tmp],
                                    text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("FAILED", result.stdout + result.stderr)
            self.assertEqual(list(Path(tmp).iterdir()), [image])

    @unittest.skipUnless(os.getenv("MALI_ARCHIVE"), "optional local image.tar.zst")
    def test_pinned_mali_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["bash", TOOLS / "extract-llvm.sh", os.environ["MALI_ARCHIVE"],
                            tmp], check=True)
            llvm = Path(tmp)
            for name in ("clang++", "llvm-config", "llvm-spirv", "clang-offload-bundler", "llc"):
                self.assertTrue(os.access(llvm / "bin" / name, os.X_OK), name)
            config = (llvm / "lib/cmake/llvm/LLVMConfig.cmake").read_text()
            self.assertIn("set(LLVM_PACKAGE_VERSION 23.1.2)", config)
            self.assertIn("set(LLVM_TARGETS_TO_BUILD X86;AArch64;SPIRV)", config)
            self.assertFalse((llvm / "opt").exists())


if __name__ == "__main__":
    unittest.main()
