#!/usr/bin/env python3
"""Approve the oldest waiting scheduler-gate run for every idle CI machine.

Runs as a systemd service with the GitHub App credentials in
$CREDENTIALS_DIRECTORY/app.json. State is read from GitHub on every poll.
--pause MACHINE and --unpause MACHINE (run as root) stop and restart new jobs on one machine.
"""

import argparse
import base64
import datetime
import fcntl
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding

REPO = "CHIP-SPV/chipStar"
API = "https://api.github.com"
PORT = 19876
HOLD_SECONDS = 120
RETRY_SECONDS = 600
YOUNG_SECONDS = 60
WORKFLOWS = {  # workflow file -> (gate environment, machine); order is lane precedence
    "unit-tests-riscv-pocl.yml": ("ci-linux-riscv64", "k3"),
    "unit-tests-x86-intel.yml": ("ci-linux-intel-gpu", "meatloaf"),
    "unit-tests-x86-pocl.yml": ("ci-linux-x86-cpu", "cupcake"),
    "unit-tests-amd-rusticl.yml": ("ci-linux-amd-gpu", "cupcake"),
    "unit-tests-vulkan.yml": ("ci-linux-vulkan", "cupcake"),
    "unit-tests-arm64-mali.yml": ("ci-linux-arm64-mali", "salami"),
    "unit-tests-macos-pocl.yml": ("ci-macos-arm64", "pastrami"),
    "unit-tests-macos-vulkan.yml": ("ci-macos-arm64", "pastrami"),
}
RANK = {wf: i for i, wf in enumerate(WORKFLOWS)}
LABELS = {  # lowercased runs-on label set -> machine
    frozenset({"rusticl"}): "cupcake",
    frozenset({"cupcake-vulkan"}): "cupcake",
    frozenset({"self-hosted", "linux", "x64"}): "meatloaf",
    frozenset({"self-hosted", "intel-dgpu"}): "meatloaf",
    frozenset({"self-hosted", "linux", "arm64"}): "salami",
    frozenset({"self-hosted", "arm64", "macos"}): "pastrami",
    frozenset({"self-hosted", "riscv64", "k3"}): "k3",
}
OTHER = {
    "libraries-presubmit.yml",
    "libs-apps.yml",
}  # other workflows with self-hosted jobs
CHECK = "CI dispatcher / FIFO"
LLVM_PATH = ".github/workflows/test-llvm-patches.yml"
LLVM_HOSTS = {"cupcake", "pastrami", "salami", "meatloaf"}
LLVM_DETECT = "Detect changed LLVM versions"
LLVM_CROSS = "Cross-build LLVM 23 for salami (aarch64)"
LLVM_FIXED = {  # job name -> machine it occupies
    "Build LLVM 21 and test chipStar (rusticl W6400)": "cupcake",
    "Install LLVM 21 on main branch (rusticl)": "cupcake",
    "Step 1: Configure LLVM 23 (macOS)": "pastrami",
    "Build LLVM 23 (macOS) and test chipStar": "pastrami",
    "Install LLVM 23 on main branch (macOS)": "pastrami",
    LLVM_CROSS: "meatloaf",
    "Test chipStar on salami with cross-built LLVM 23": "salami",
}
LLVM_VARIANTS = {
    "21": "(21, 21)",
    "22-native": "(22, 22-native, -native, --variant native)",
    "22-translator": "(22, 22-translator, -translator, --variant...",
    "23": "(23, 23, --variant native)",
}
LLVM_GROUPS = {  # matrix placeholder name -> expanded job names; all run on meatloaf
    "Step 1: Configure all LLVM versions and verify patches": {
        f"Step 1: Configure all LLVM versions and verify patches {v}"
        for v in LLVM_VARIANTS.values()
    },
    "Build LLVM ${{ matrix.build-id }} and test chipStar": {
        f"Build LLVM {v} and test chipStar" for v in LLVM_VARIANTS
    },
    "Install LLVM ${{ matrix.build-id }} on main branch": {
        f"Install LLVM {v} on main branch" for v in LLVM_VARIANTS
    },
}
MACHINES = sorted({m for _, m in WORKFLOWS.values()})
PAUSE_FILE = "/var/lib/ci-dispatcher/paused"  # machines that get no new jobs

token = {"value": None, "time": 0.0}
rate = {"remaining": "?"}  # last X-RateLimit-Remaining seen
approved = {}  # run id -> (machine, approval time, run attempt)
failed = {}  # run id -> time of a failed approval
fails = {}  # run id -> consecutive failed approvals
classified = set()  # (run id, attempt) of PR runs whose jobs were already checked
tracked = {}  # head sha -> {"id": check id, "shown": (status, title, summary)}
budget = [0]  # check API calls left in this poll
pending = set()  # open PR heads whose old Check is not looked up yet
first = [True]  # no poll has completed yet in this process
held = [set()]  # paused machines as last logged
wake = threading.Event()


def b64(data):
    return base64.urlsafe_b64encode(data).rstrip(b"=")


def call(url, bearer, method="GET", body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Authorization", f"Bearer {bearer}")
    req.add_header("Accept", "application/vnd.github+json")
    req.add_header("X-GitHub-Api-Version", "2022-11-28")
    req.add_header("User-Agent", "chipStar-fifo-scheduler")
    if data is not None:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw = resp.read()
        rate["remaining"] = resp.headers.get("X-RateLimit-Remaining", "?")
        return (json.loads(raw) if raw else {}), resp.headers.get("Link", "")


def get_token():
    if token["value"] and time.time() - token["time"] < 50 * 60:
        return token["value"]
    with open(os.path.join(os.environ["CREDENTIALS_DIRECTORY"], "app.json")) as f:
        app = json.load(f)
    token["app"] = app["id"]
    now = int(time.time())
    head = b64(json.dumps({"alg": "RS256", "typ": "JWT"}).encode())
    claims = b64(
        json.dumps({"iat": now - 60, "exp": now + 540, "iss": app["id"]}).encode()
    )
    key = serialization.load_pem_private_key(app["pem"].encode(), password=None)
    sig = key.sign(head + b"." + claims, padding.PKCS1v15(), hashes.SHA256())
    jwt = (head + b"." + claims + b"." + b64(sig)).decode()
    inst, _ = call(f"{API}/repos/{REPO}/installation", jwt)
    tok, _ = call(
        f"{API}/app/installations/{inst['id']}/access_tokens", jwt, "POST", {}
    )
    token.update(value=tok["token"], time=time.time())
    return token["value"]


def gh(path, method="GET", body=None):
    return call(API + path, get_token(), method, body)[0]


def pages(path, key):
    url, out = API + path, []
    while url:
        data, link = call(url, get_token())
        out += data if key is None else data[key]
        m = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = m.group(1) if m else None
    return out


def age(ts):
    return time.time() - datetime.datetime.fromisoformat(ts).timestamp()


def busy_machines():
    """Return ({machine: reason}, queued or running runs of our workflows)."""
    why, runs = {}, []
    for status in ("queued", "in_progress"):
        runs += pages(
            f"/repos/{REPO}/actions/runs?status={status}&per_page=100", "workflow_runs"
        )
    runs = list({r["id"]: r for r in runs}.values())
    for run in runs:
        if run["id"] in approved and approved[run["id"]][2] != run["run_attempt"]:
            del approved[run["id"]]  # a new attempt is classified afresh
    live = {r["id"] for r in runs}
    classified.difference_update({c for c in classified if c[0] not in live})
    for run in runs:
        wf, rid = os.path.basename(run["path"]), run["id"]
        if wf in WORKFLOWS:
            key = (rid, run["run_attempt"])
            pr_run = run["event"] == "pull_request"
            if rid in approved or (pr_run and key in classified):
                continue
        elif wf not in OTHER:
            continue
        jobs = pages(f"/repos/{REPO}/actions/runs/{rid}/jobs?per_page=100", "jobs")
        mine = building = False
        for job in jobs:
            m = LABELS.get(frozenset(x.lower() for x in job["labels"]))
            running = job["status"] in ("queued", "in_progress")
            gate = job["name"] == "scheduler-gate" and (
                running
                or (job["status"] == "completed" and job["conclusion"] == "success")
            )
            if wf in WORKFLOWS:
                mine = mine or gate or (running and m is not None)
                building = building or (running and m is None)
            elif running and m:
                why.setdefault(m, f"job {job['name']} in run {rid}")
        if wf in WORKFLOWS:
            young = age(run.get("run_started_at") or run["created_at"])
            # no run is approved in its first minute, so a queued gate there is a new one
            fresh = pr_run and run["run_attempt"] == 1 and young < YOUNG_SECONDS
            # mine: approved by an earlier process or a re-run, or needs no approval
            if mine and not fresh:
                approved[rid] = (WORKFLOWS[wf][1], time.time(), run["run_attempt"])
            elif young < YOUNG_SECONDS:  # GitHub is still creating its jobs
                if run["run_attempt"] > 1 or not pr_run:
                    why.setdefault(WORKFLOWS[wf][1], f"new run {rid}")
            elif pr_run and (building or (not jobs and young > 3600)):
                classified.add(key)
    for rid, (m, t, _) in list(approved.items()):
        gone = False
        if rid not in live and time.time() - t >= HOLD_SECONDS:
            try:
                state = gh(f"/repos/{REPO}/actions/runs/{rid}")["status"]
                gone = state == "completed"
                if state == "waiting":  # released only if the gate never started
                    jobs = pages(
                        f"/repos/{REPO}/actions/runs/{rid}/jobs?per_page=100", "jobs"
                    )
                    gone = any(
                        j["name"] == "scheduler-gate" and j["status"] == "waiting"
                        for j in jobs
                    )
            except urllib.error.HTTPError as e:
                gone = e.code == 404
            except Exception as e:  # noqa: BLE001
                print(f"run {rid} read failed: {e}", file=sys.stderr, flush=True)
        if gone:
            del approved[rid]
        else:
            why.setdefault(m, f"approved run {rid}")
    for run in runs:
        if run["path"].split("@")[0] != LLVM_PATH:
            continue
        jobs = pages(
            f"/repos/{REPO}/actions/runs/{run['id']}/jobs?per_page=100", "jobs"
        )
        if not jobs:  # a run can sit queued with no jobs
            continue
        names = {j["name"] for j in jobs}
        done = {j["name"] for j in jobs if j["status"] == "completed"}
        if LLVM_DETECT not in done:
            hosts = set(LLVM_HOSTS)
        else:
            hosts = {h for n, h in LLVM_FIXED.items() if n not in done}
            if LLVM_CROSS not in done:
                hosts.add("salami")  # its ssh/rsync runs before the ARM job starts
            for placeholder, variants in LLVM_GROUPS.items():
                present = names & variants
                if placeholder not in names and (not present or not present <= done):
                    hosts.add("meatloaf")
        hosts |= {
            LABELS.get(frozenset(x.lower() for x in j["labels"]))
            for j in jobs
            if j["status"] != "completed"
        } - {None}
        for h in hosts:
            why.setdefault(h, f"LLVM run {run['id']}")
    return why, [r for r in runs if os.path.basename(r["path"]) in WORKFLOWS]


class Spent(Exception):
    pass


def chk(path, method="GET", body=None):
    if budget[0] <= 0:
        raise Spent
    budget[0] -= 1
    return gh(path, method, body)


def sync(sha, want, prs):
    st = tracked.get(sha)
    if want is None:  # finish the check
        runs = chk(
            f"/repos/{REPO}/actions/runs?head_sha={sha}&event=pull_request&per_page=100"
        )
        newest = {}
        for r in runs["workflow_runs"]:
            wf = os.path.basename(r["path"])
            if wf in WORKFLOWS and (wf not in newest or r["id"] > newest[wf]["id"]):
                newest[wf] = r
        runs = list(newest.values())
        if all(r["status"] == "completed" for r in runs):
            cs = {r["conclusion"] for r in runs}
            c = (
                "failure"
                if cs & {"failure", "timed_out", "startup_failure"}
                else "cancelled"
                if "cancelled" in cs
                else "success"
                if cs == {"success"}
                else "neutral"
            )
            out = {
                "title": f"Scheduling complete \u00b7 Actions result {c}",
                "summary": "Scheduling for this head has finished.",
            }
        elif sha not in prs:
            c = "cancelled"
            out = {
                "title": "Scheduling stopped",
                "summary": "This commit is no longer the head of an open, ready PR.",
            }
        else:
            return
        chk(
            f"/repos/{REPO}/check-runs/{st['id']}",
            "PATCH",
            {"status": "completed", "conclusion": c, "output": out},
        )
        del tracked[sha]
        return
    status, title, summary, url = want
    out = {"title": title, "summary": summary}
    if st is None:
        q = urllib.parse.quote(CHECK, safe="")
        found = chk(
            f"/repos/{REPO}/commits/{sha}/check-runs?check_name={q}&filter=latest&per_page=100"
        )
        found = [
            c
            for c in found["check_runs"]
            if (c["app"] or {}).get("id") == token["app"] and c["status"] != "completed"
        ]
        if found:
            st = {"id": found[0]["id"], "shown": None}
        else:
            body = {"name": CHECK, "head_sha": sha, "status": status, "output": out}
            if url:
                body["details_url"] = url
            st = {
                "id": chk(f"/repos/{REPO}/check-runs", "POST", body)["id"],
                "shown": want[:3],
            }
        tracked[sha] = st
    if st["shown"] != want[:3]:
        body = {"status": status, "output": out}
        if url:
            body["details_url"] = url
        chk(f"/repos/{REPO}/check-runs/{st['id']}", "PATCH", body)
        st["shown"] = want[:3]


def update_checks(heads, ranked, act, prs):
    budget[0] = 10
    todo = []
    for pos, sha in enumerate(ranked, 1):
        rs = heads[sha]
        a = sum(r["id"] in approved for r in act.get(sha, []))
        oldest = min(rs, key=lambda r: (r["created_at"], r["id"]))
        summary = (
            f"PR #{prs[sha]['number']}: {len(rs)} lanes waiting, {a} admitted. Each machine "
            "advances independently; the position is this PR's place in the FIFO queue."
        )
        url = f"https://github.com/{REPO}/actions/runs/{oldest['id']}"
        todo.append(
            (
                sha,
                (
                    "in_progress",
                    f"FIFO position {pos}",
                    summary,
                    url,
                ),
            )
        )
    for sha in act:
        if sha not in heads and sha in prs:
            todo.append(
                (
                    sha,
                    (
                        "in_progress",
                        "No lanes waiting",
                        "No lane of this head is waiting for a machine.",
                        None,
                    ),
                )
            )
    todo += [
        (s, None) for s in tracked if s not in prs or (s not in heads and s not in act)
    ]
    todo.sort(key=lambda t: t[1] is not None)  # finishes first
    for sha, want in todo:
        try:
            sync(sha, want, prs)
        except Spent:
            break
        except Exception as e:  # noqa: BLE001
            print(
                f"check {sha[:10]} failed: {type(e).__name__}: {e}",
                file=sys.stderr,
                flush=True,
            )


def adopt(open_prs):
    """Track Checks an earlier process left in progress so they get finished."""
    if first[0]:
        pending.update(
            pr["head"]["sha"]
            for pr in open_prs
            if (pr["head"]["repo"] or {}).get("full_name") == REPO
        )
    q = urllib.parse.quote(CHECK, safe="")
    for sha in list(pending):
        try:
            for c in gh(
                f"/repos/{REPO}/commits/{sha}/check-runs?check_name={q}&per_page=100"
            )["check_runs"]:
                ours = (c["app"] or {}).get("id") == token["app"]
                if ours and c["status"] != "completed":
                    tracked.setdefault(sha, {"id": c["id"], "shown": None})
                    break
        except urllib.error.HTTPError as e:
            if e.code not in (404, 422):
                print(f"adopt {sha[:10]} failed: {e}", file=sys.stderr, flush=True)
                continue
        except Exception as e:  # noqa: BLE001
            print(f"adopt {sha[:10]} failed: {e}", file=sys.stderr, flush=True)
            continue
        pending.discard(sha)


def wanted(run, prs):
    if (run.get("head_repository") or {}).get("full_name") != REPO:
        return False
    if run["event"] == "workflow_dispatch":
        return True
    pr = prs.get(run["head_sha"])
    # a run older than its PR belongs to an earlier, closed PR with the same head
    return (
        run["event"] == "pull_request" and pr and run["created_at"] >= pr["created_at"]
    )


def paused():
    try:
        with open(PAUSE_FILE) as f:
            return set(f.read().split()) & set(MACHINES)
    except FileNotFoundError:
        return set()


def poll(dry):
    why, active = busy_machines()
    now = paused()
    if now != held[0]:
        print(f"paused machines: {sorted(now)}", flush=True)
        held[0] = now
    for m in now:
        why.setdefault(m, "paused")
    for rid in [k for k, t in failed.items() if time.time() - t >= RETRY_SECONDS]:
        del failed[rid]
    prs = {}  # head sha -> open, non-draft PR from this repository
    open_prs = pages(f"/repos/{REPO}/pulls?state=open&per_page=100", None)
    for pr in open_prs:
        if not pr["draft"] and (pr["head"]["repo"] or {}).get("full_name") == REPO:
            prs[pr["head"]["sha"]] = pr
    runs = []
    for wf in WORKFLOWS:
        runs += pages(
            f"/repos/{REPO}/actions/workflows/{wf}/runs?status=waiting&per_page=100",
            "workflow_runs",
        )
    runs = [r for r in runs if wanted(r, prs)]
    for rid in [k for k in fails if k not in {r["id"] for r in runs}]:
        del fails[rid]

    def order(r):  # PR runs by PR creation time, dispatch runs by their own
        rank = RANK[os.path.basename(r["path"])]
        if r["event"] == "pull_request":
            pr = prs[r["head_sha"]]
            return pr["created_at"], pr["number"], rank
        return r["created_at"], 0, rank

    def who(r):
        return (
            f"PR {prs[r['head_sha']]['number']}"
            if r["event"] == "pull_request"
            else "dispatch"
        )

    heads, act = {}, {}
    for r in runs:
        if r["event"] == "pull_request":
            heads.setdefault(r["head_sha"], []).append(r)
    for r in active:
        if r["event"] == "pull_request":
            act.setdefault(r["head_sha"], []).append(r)
    runs.sort(key=order)
    taken, next_up, count = (set() if dry else set(why)), {}, 0
    for run in runs:
        if not dry and len(taken) == len(MACHINES):
            break
        wf = os.path.basename(run["path"])
        env, machine = WORKFLOWS[wf]
        if (
            machine in taken
            or machine in next_up
            or run["id"] in approved
            or run["id"] in failed
        ):
            continue
        if dry:
            next_up[machine] = (
                f"run {run['id']} {who(run)} created {order(run)[0]} {wf}"
            )
            continue
        if first[0]:  # only rediscover what an earlier process approved
            continue
        if age(run["created_at"]) < YOUNG_SECONDS:
            taken.add(machine)  # its sibling lanes may not be waiting yet
            continue
        # held before the call: a failed or lost response may still have approved it
        approved[run["id"]] = (machine, time.time(), run["run_attempt"])
        taken.add(machine)
        try:
            gh(
                f"/repos/{REPO}/actions/runs/{run['id']}/deployment_protection_rule",
                "POST",
                {
                    "environment_name": env,
                    "state": "approved",
                    "comment": "Approved by the FIFO scheduler",
                },
            )
        except urllib.error.HTTPError as e:
            fails[run["id"]] = fails.get(run["id"], 0) + 1
            if fails[run["id"]] >= 3 or (
                400 <= e.code < 500 and e.code not in (403, 429)
            ):
                failed[run["id"]] = time.time()
                del fails[run["id"]]
            print(
                f"approve run {run['id']} failed: {e.code} {e.read().decode(errors='replace')}",
                flush=True,
            )
            continue
        fails.pop(run["id"], None)
        count += 1
        print(
            f"approved run {run['id']} {who(run)} {wf} env {env} machine {machine}",
            flush=True,
        )
    ranked = sorted(heads, key=lambda s: (prs[s]["created_at"], prs[s]["number"]))
    if dry:
        for m in MACHINES:
            state = f"busy ({why[m]})" if m in why else "free"
            print(f"{m}: {state}, next: {next_up.get(m, 'none')}", flush=True)
        for pos, sha in enumerate(ranked[:10], 1):
            print(
                f"position {pos}: PR {prs[sha]['number']} created {prs[sha]['created_at']} "
                f"head {sha[:10]} waiting {len(heads[sha])} admitted {len(act.get(sha, []))}",
                flush=True,
            )
    else:
        adopt(open_prs)
        update_checks(heads, ranked, act, prs)
    print(
        f"poll: busy {sorted(why)}, waiting {len(runs)}, approved {count}, rate {rate['remaining']}",
        flush=True,
    )
    first[0] = False


class Hook(BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self.send_response(204)
        self.end_headers()
        wake.set()

    def do_GET(self):
        self.send_response(405)
        self.end_headers()

    def log_message(self, *args):
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="poll once, approve nothing, report what would be approved, and exit",
    )
    ap.add_argument(
        "--pause", metavar="MACHINE", choices=MACHINES, help="give MACHINE no new jobs; running jobs finish"
    )
    ap.add_argument(
        "--unpause", metavar="MACHINE", choices=MACHINES, help="let MACHINE take new jobs again"
    )
    args = ap.parse_args()
    if args.pause or args.unpause:
        with open(PAUSE_FILE + ".lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            now = (paused() | {args.pause}) - {args.unpause, None}
            with open(PAUSE_FILE + ".new", "w") as f:
                f.write("".join(m + "\n" for m in sorted(now)))
            os.chmod(PAUSE_FILE + ".new", 0o644)
            os.replace(PAUSE_FILE + ".new", PAUSE_FILE)
        print(f"paused machines: {sorted(now)}")
        return
    if not args.dry_run:
        server = HTTPServer(("127.0.0.1", PORT), Hook)
        threading.Thread(target=server.serve_forever, daemon=True).start()
    while True:
        try:
            poll(args.dry_run)
        except Exception as e:  # noqa: BLE001
            print(
                f"poll failed: {type(e).__name__}: {e} status={getattr(e, 'code', None)}",
                file=sys.stderr,
                flush=True,
            )
        if args.dry_run:
            return
        time.sleep(30)
        wake.wait(60)
        wake.clear()


if __name__ == "__main__":
    main()
