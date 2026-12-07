"""Launch one front-end service and register it in ``runs/<run_id>/services.json``.

    python -m perturb_eval.services.serve --run-dir $PE/runs/<id> --name mock-oracle \
        --system-id mock --engine mock --mock-mode oracle --answers answers.json \
        --model-manifest-sha256 <sha> --system-config-sha256 <sha>

Ports: 20000 + 10*slot (slot 0..99), below the kernel ephemeral range Harbor's sandboxes draw from, leased
through the shared flock lease dir so concurrent services on a node never collide.
"""

from __future__ import annotations

import argparse
import os
import signal
import socket
import socket as _s
import sys
import threading
import time
from pathlib import Path

from .app import FrontEnd, FrontEndConfig, create_app, utcnow
from .discovery import ServiceEntry, register_service, unregister_service, write_token

PORT_BASE, PORT_STEP, N_SLOTS = 20000, 10, 100


def lease_frontend_port() -> tuple[int, int]:
    from ..harbor.hpc.guard import lease_port

    for slot in range(N_SLOTS):
        port = PORT_BASE + PORT_STEP * slot
        fd = lease_port(port)
        if fd is None:
            continue
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
            except OSError:
                os.close(fd)
                continue
        return port, fd
    raise RuntimeError("no free front-end port slot")


def build_engine(args):
    if args.engine == "mock":
        from .mock_engine import MockEngine

        return MockEngine(args.mock_mode, Path(args.answers) if args.answers else None, hang_s=args.hang_s)
    if args.engine == "replay":
        from .replay_engine import ReplayOnlyEngine

        return ReplayOnlyEngine(args.system_id, deterministic=args.deterministic)
    if args.engine == "socket":
        from .socket_engine import SocketEngine

        return SocketEngine(args.engine_socket, name=args.system_id, deterministic=args.deterministic)
    raise SystemExit(f"unknown engine {args.engine}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--run-id")
    ap.add_argument("--name", required=True, help="logical service name used in job YAMLs")
    ap.add_argument("--system-id", required=True)
    ap.add_argument("--system-config-sha256", required=True)
    ap.add_argument("--model-manifest-sha256", required=True)
    ap.add_argument("--engine", choices=["mock", "socket", "replay"], required=True)
    ap.add_argument("--mock-mode", default="oracle")
    ap.add_argument("--answers")
    ap.add_argument("--hang-s", type=float, default=3600.0)
    ap.add_argument("--engine-socket")
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--writer", default=os.environ.get("SLURM_JOB_ID", f"pid{os.getpid()}"))
    args = ap.parse_args(argv)

    import uvicorn

    run_dir = Path(args.run_dir).resolve()
    run_id = args.run_id or run_dir.name
    token_file = run_dir / "secrets" / f"{args.name}.token"
    token = write_token(token_file)
    port, lease_fd = lease_frontend_port()
    core = FrontEnd(FrontEndConfig(run_id=run_id, system_id=args.system_id,
                                   system_config_sha256=args.system_config_sha256,
                                   model_manifest_sha256=args.model_manifest_sha256, token=token,
                                   run_dir=run_dir, writer=args.writer), build_engine(args))
    server = uvicorn.Server(uvicorn.Config(create_app(core), host="127.0.0.1", port=port, log_level="warning",
                                           access_log=False, timeout_graceful_shutdown=5))
    services_json = run_dir / "services.json"
    pid = os.getpid()

    def _register():
        while not server.started:
            time.sleep(0.05)
        register_service(services_json, args.name, ServiceEntry(
            url=f"http://127.0.0.1:{port}", token_file=str(token_file), system_id=args.system_id,
            system_config_sha256=args.system_config_sha256, model_manifest_sha256=args.model_manifest_sha256,
            run_dir=str(run_dir), host=_s.gethostname(), pid=pid, started_utc=utcnow()))
        print(f"[pe-serve] {args.name} ready on 127.0.0.1:{port} (engine={core.engine.name})", flush=True)

    threading.Thread(target=_register, daemon=True).start()

    def _term(signum, frame):
        server.should_exit = True

    signal.signal(signal.SIGTERM, _term)
    try:
        server.run()
    finally:
        unregister_service(services_json, args.name, pid)
        os.close(lease_fd)
    return 0


if __name__ == "__main__":
    sys.exit(main())
