# Ported from 6S978 src/dnaharness/harbor_ext/singularity_guard.py
# blob 91d421fcb5af14cc7f46d09a9d0ca3d063b9fe4d (untracked working-tree file); ported 2026-12-06 for Perturb-Eval. No dnaharness import.
# One change to the ported logic, 2026-12-13 (DR-058): ``stop`` survives a server that exits just as its 5 s grace ends.
# The port-lease directory default is intentionally SHARED with dnah/RegMech harbor processes.
"""Port-collision guard for Harbor 0.27's SingularityEnvironment (installed into every `harbor` process by
slurm/pyhooks/sitecustomize.py, next to the sandbox reaper). Opt out with DNAH_SINGULARITY_GUARD=0.

The bug (seen 2026-12-05 in the RegMech CPU smoke, 1 of 144 trials):
  * `_reserve_port` binds port 0, and the socket is closed just before `singularity exec ... --port P`;
  * `_start_server` declares the sandbox ready as soon as GET localhost:P/health returns 200 while its own
    CLI process is still alive.
Two concurrent trials (in one harbor process or across processes on the node: sandboxes share the host
network) can be handed the same P. The second trial's server then fails to bind (Errno 98) a second later,
but its health check has already been answered by the FIRST trial's server. Every later exec / upload /
download / verifier command of the second trial then runs inside the first trial's container. That is
silent cross-trial contamination: the wrong /task, the wrong /logs, and a verifier that can score another
trial's answer. Harbor's own guard only catches the case where our process has already died.

Two layers:
  * Node-wide port leases. Every reserved port is also flock()ed under $DNAH_PORT_LEASE_DIR (default
    /tmp/dnah-harbor-ports-<uid>, node-local and shared by all of this user's harbor processes), and the
    lease is held until the environment stops. Cooperating processes therefore never hand out a port that
    another live sandbox is using or about to bind. flock conflicts between separate opens even inside one
    process, and is released by the kernel if the process dies.
  * Identity check. After `_start_server` returns, a random nonce is written to OUR host staging dir and read
    back through the server (`cat /staging/.dnah_nonce`). A server whose /staging is not ours fails. Our
    server is then torn down and the start retried on a fresh port (3 attempts); after that the trial fails
    loudly (an environment error, eligible for the infra-only retry) instead of sharing a sandbox.
"""
from __future__ import annotations

import fcntl
import json
import os
import secrets
import threading
from typing import Optional, Tuple

LEASE_DIR = os.environ.get("DNAH_PORT_LEASE_DIR", f"/tmp/dnah-harbor-ports-{os.getuid()}")
MAX_LEASE_TRIES = 64
IDENTITY_ATTEMPTS = 3
NONCE_NAME = ".dnah_nonce"

stats = {"leases": 0, "lease_skips": 0, "identity_ok": 0, "identity_fail": 0, "stop_races": 0}
_lock = threading.Lock()
_installed = False


def lease_port(port: int) -> Optional[int]:
    """Exclusive non-blocking lease on `port` -> fd (hold it), or None if another sandbox holds it."""
    os.makedirs(LEASE_DIR, mode=0o700, exist_ok=True)
    fd = os.open(os.path.join(LEASE_DIR, f"{int(port)}.lock"), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        return None
    return fd


def release(env) -> None:
    lease = getattr(env, "_dnah_lease", None)
    env._dnah_lease = None
    if lease:
        try:
            os.close(lease[1])                  # closing the only fd drops the flock
        except OSError:
            pass


def _patched_reserve(orig):
    def _reserve_port(self):
        for _ in range(MAX_LEASE_TRIES):
            sock, port = orig(self)             # socket stays bound: the kernel will not reissue `port` now
            fd = lease_port(port)
            if fd is not None:
                release(self)                   # a port retry inside _start_server drops the previous lease
                self._dnah_lease = (port, fd)
                with _lock:
                    stats["leases"] += 1
                return sock, port
            sock.close()
            with _lock:
                stats["lease_skips"] += 1
        raise RuntimeError(f"[dnah] no leasable port after {MAX_LEASE_TRIES} tries ({LEASE_DIR})")
    return _reserve_port


async def identity_ok(env) -> Tuple[bool, str]:
    """True iff the server answering on env's port sees env's own staging dir at /staging."""
    staging = getattr(env, "_staging_dir", None)
    if staging is None:
        return False, "no staging dir"
    nonce = secrets.token_hex(16)
    p = staging / NONCE_NAME
    p.write_text(nonce)
    try:
        r = await env.exec(f"cat /staging/{NONCE_NAME}", timeout_sec=30)
    except Exception as e:                      # connection refused / timeout: not a usable sandbox either
        return False, f"exec failed: {type(e).__name__}: {str(e)[:120]}"
    finally:
        try:
            p.unlink()
        except OSError:
            pass
    got = (r.stdout or "").strip()
    if r.return_code == 0 and got == nonce:
        return True, "ok"
    return False, f"rc={r.return_code} read={got[:40]!r} err={(r.stderr or '')[:120]!r}"


def _patched_start(orig):
    async def _start_server(self):
        last = None
        for attempt in range(IDENTITY_ATTEMPTS):
            await orig(self)
            ok, detail = await identity_ok(self)
            if ok:
                with _lock:
                    stats["identity_ok"] += 1
                return
            with _lock:
                stats["identity_fail"] += 1
            msg = (f"[dnah] sandbox identity check failed on port {getattr(self, '_server_port', None)} "
                   f"(attempt {attempt + 1}/{IDENTITY_ATTEMPTS}): {detail}")
            self.logger.warning(msg)
            last = RuntimeError(msg)
            await self._cleanup_server_resources()   # kills OUR server, removes our staging dir
            release(self)
        raise last
    return _start_server


def _patched_stop(orig):
    async def stop(self, delete: bool):
        try:
            try:
                return await orig(self, delete)
            except ProcessLookupError:
                # Harbor's stop() waits 5 s after SIGTERM, then calls kill(). A server that exits in between makes
                # asyncio's kill() raise, and the rest of the cleanup is skipped. The server is gone, which is what
                # stop() wants: run stop() again, which now skips the kill and finishes the cleanup.
                proc = getattr(self, "_server_process", None)
                if proc is None or proc.returncode is None:
                    raise
                with _lock:
                    stats["stop_races"] += 1
                return await orig(self, delete)
        finally:
            release(self)
    return stop


def install() -> bool:
    """Idempotent. Returns True if the harbor singularity environment was patched."""
    global _installed
    if _installed:
        return True
    if os.environ.get("PE_SINGULARITY_GUARD", os.environ.get("DNAH_SINGULARITY_GUARD", "1")) == "0":
        return False
    try:
        from harbor.environments.singularity import singularity as sing
    except Exception:
        return False
    cls = sing.SingularityEnvironment
    for name in ("_reserve_port", "_start_server", "stop", "_cleanup_server_resources", "exec"):
        if not hasattr(cls, name):              # unknown Harbor layout: leave it alone, loudly
            raise RuntimeError(f"[dnah] singularity guard: SingularityEnvironment lacks {name}")
    import atexit
    import sys
    atexit.register(lambda: print(f"[dnah] singularity guard stats: {json.dumps(stats, sort_keys=True)}",
                                  file=sys.stderr))
    cls._reserve_port = _patched_reserve(cls._reserve_port)
    cls._start_server = _patched_start(cls._start_server)
    cls.stop = _patched_stop(cls.stop)
    _installed = True
    return True
