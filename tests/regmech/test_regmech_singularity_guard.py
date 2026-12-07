"""Port-collision guard (harbor_ext.singularity_guard): leases are exclusive across opens, released on stop
and on port retry; the identity check passes only when the answering server sees OUR staging dir, and a
collided start is torn down and retried on a fresh port."""
import asyncio
import types
from pathlib import Path

import pytest

from dnaharness.harbor_ext import singularity_guard as G


@pytest.fixture(autouse=True)
def lease_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "LEASE_DIR", str(tmp_path / "leases"))


def test_lease_exclusive_and_released():
    fd = G.lease_port(45678)
    assert fd is not None
    assert G.lease_port(45678) is None              # second open in the same process conflicts
    env = types.SimpleNamespace(_dnah_lease=(45678, fd))
    G.release(env)
    fd2 = G.lease_port(45678)
    assert fd2 is not None
    G.release(types.SimpleNamespace(_dnah_lease=(45678, fd2)))


class _Sock:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


class FakeEnv:
    """Stands in for SingularityEnvironment: `servers` maps port -> the staging dir its server sees."""
    servers = {}

    def __init__(self, tmp: Path, ports):
        self.tmp, self.ports = tmp, list(ports)
        self._staging_dir = None
        self._server_port = None
        self._dnah_lease = None
        self.cleanups = 0
        self.logger = types.SimpleNamespace(warning=lambda *a, **k: None)

    def _reserve_port(self):
        return _Sock(), self.ports.pop(0)

    async def _start_server(self):
        sock, port = self._reserve_port()
        self._server_port = port
        self._staging_dir = self.tmp / f"staging-{port}-{id(self)}"
        self._staging_dir.mkdir()
        FakeEnv.servers.setdefault(port, self._staging_dir)      # first binder wins the port

    async def _cleanup_server_resources(self):
        self.cleanups += 1

    async def exec(self, command, timeout_sec=None):
        staging = FakeEnv.servers[self._server_port]
        f = staging / command.split("/staging/")[1]
        ok = f.exists()
        return types.SimpleNamespace(return_code=0 if ok else 1, stdout=f.read_text() if ok else "",
                                     stderr="" if ok else "No such file")

    async def stop(self, delete):
        return None


def _patch():
    cls = type("Patched", (FakeEnv,), {})
    cls._reserve_port = G._patched_reserve(FakeEnv._reserve_port)
    cls._start_server = G._patched_start(FakeEnv._start_server)
    cls.stop = G._patched_stop(FakeEnv.stop)
    return cls


def test_lease_skips_port_held_by_live_sandbox(tmp_path):
    Patched = _patch()
    FakeEnv.servers = {}
    a = Patched(tmp_path, [40001])
    asyncio.run(a._start_server())
    assert a._server_port == 40001 and a._dnah_lease[0] == 40001
    b = Patched(tmp_path, [40001, 40002])                        # kernel hands b the same port first
    asyncio.run(b._start_server())
    assert b._server_port == 40002                               # lease forced a different port
    asyncio.run(a.stop(False))
    assert a._dnah_lease is None and G.lease_port(40001) is not None


def test_identity_failure_restarts_on_fresh_port(tmp_path):
    Patched = _patch()
    FakeEnv.servers = {40011: tmp_path}                          # a foreign server already owns 40011
    e = Patched(tmp_path, [40011, 40012])
    asyncio.run(e._start_server())
    assert e._server_port == 40012 and e.cleanups == 1
    assert G.stats["identity_fail"] >= 1


def test_identity_failure_exhausted_is_loud(tmp_path):
    Patched = _patch()
    FakeEnv.servers = {p: tmp_path for p in (40021, 40022, 40023)}
    e = Patched(tmp_path, [40021, 40022, 40023])
    with pytest.raises(RuntimeError, match="identity check failed"):
        asyncio.run(e._start_server())
    assert e._dnah_lease is None


def test_install_patches_real_harbor():
    pytest.importorskip("harbor.environments.singularity.singularity")
    from harbor.environments.singularity import singularity as sing
    assert G.install() is True
    assert G.install() is True                                   # idempotent
    assert sing.SingularityEnvironment._start_server.__qualname__.startswith("_patched_start")
    assert sing.SingularityEnvironment._reserve_port.__qualname__.startswith("_patched_reserve")
    assert sing.SingularityEnvironment.stop.__qualname__.startswith("_patched_stop")
