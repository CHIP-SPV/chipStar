"""CMake launcher for hosted Mali HIP compiles. Never cache links or build trees."""

import hashlib
import os
from pathlib import Path
import subprocess
import sys


work = Path(sys.argv[1])
cmd = sys.argv[2:]
tools = os.environ.get("MALI_CACHE_KEY")
if (not tools or "-c" not in cmd or "-o" not in cmd or "-MF" not in cmd
        or any(arg.startswith("@") for arg in cmd)
        or ("-xhip" not in cmd and Path(cmd[0]).name not in ("hipcc", "hipcc.bin"))):
    os.execvp(cmd[0], cmd)

out = cmd.index("-o") + 1
obj = Path(cmd[out])
dep = Path(cmd[cmd.index("-MF") + 1])
key = hashlib.sha256(os.fsencode("\0".join([tools, os.getcwd(), *cmd])))

# Plain -E can omit device code with the new offload driver. Re-evaluate
# includes on both sides, so a new shadowing header is visible, and the
# run-specific CHIP_INSTALL_DIR affects only objects that actually use it.
probe = Path(__file__).with_name("hip-cache-probe.h")
preprocess = cmd.copy()
preprocess[out] = "-"
deps = []
for side in ("host", "device"):
    # Clang can drop -MF on the device pass. Ask cc1 for each depfile.
    dep.unlink(missing_ok=True)
    result = subprocess.run([*preprocess, "-E", f"--offload-{side}-only",
                             "-Xclang=-dependency-file", f"-Xclang={dep}",
                             "-Wno-unused-command-line-argument", "-Werror=date-time",
                             "-include", probe], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    if (result.returncode or f"\nmali_cache_{side}\n".encode() not in result.stdout
            or not dep.is_file() or not dep.stat().st_size):
        dep.unlink(missing_ok=True)
        os.execvp(cmd[0], cmd)
    key.update(hashlib.sha256(result.stdout).digest())
    deps.append(dep.read_bytes())

# Read only the previous snapshot. Each file starts with a checksum binding
# the object to its input key. A missing, damaged or misplaced entry is a miss.
name = key.hexdigest()
previous = work / "previous" / name
current = work / "objects" / name
try:
    entry = previous.read_bytes() if previous.is_file() and not previous.is_symlink() else b""
except OSError:
    entry = b""
checksum, data = entry[:32], entry[32:]
if data and hashlib.sha256(key.digest() + data).digest() == checksum:
    obj.write_bytes(data)
    dep.write_bytes(b"".join(deps))
    # Both snapshots live on the same disposable work volume.
    previous.replace(current)
    with (work / "hits").open("a") as hits:
        hits.write(f"{obj}\n")
else:
    dep.unlink()
    status = subprocess.call(cmd)
    if status:
        sys.exit(status)
    # Clang can emit host dependencies only. Keep the compiler's records
    # and supplement them with device headers. Skip unfamiliar dependencies
    # or escaped filenames rather than trusting an incomplete key.
    if not dep.is_file() or not dep.stat().st_size:
        sys.exit(0)
    declared = dep.read_bytes().replace(b"\\\n", b" ")
    with dep.open("ab") as output:
        output.write(deps[1])
    if b"\\" in declared or not set(declared.split()) <= set(b" ".join(deps).split()):
        sys.exit(0)
    data = obj.read_bytes()
    current.write_bytes(hashlib.sha256(key.digest() + data).digest() + data)
