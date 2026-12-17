"""DR-058: a sandbox server that exits just as Harbor's grace period ends is a finished stop, not a trial exception."""
import asyncio

import pytest

from perturb_eval.harbor.hpc import guard


class _Proc:
    def __init__(self, exits: bool):
        self.returncode, self._exits, self.kills = None, exits, 0

    def kill(self):
        self.kills += 1
        if self._exits:
            self.returncode = -15
        raise ProcessLookupError()


class _Env:
    def __init__(self, exits: bool):
        self._server_process, self.cleaned, self.calls = _Proc(exits), False, 0


async def _harbor_stop(self, delete):
    """The shape of Harbor 0.27 ``SingularityEnvironment.stop``: kill a live server, then clean up."""
    self.calls += 1
    if self._server_process.returncode is None:
        self._server_process.kill()
    self.cleaned = True
    return delete


def test_exited_server_finishes_the_cleanup():
    env, n = _Env(exits=True), guard.stats["stop_races"]
    assert asyncio.run(guard._patched_stop(_harbor_stop)(env, True)) is True
    assert env.cleaned and env.calls == 2 and env._server_process.kills == 1
    assert guard.stats["stop_races"] == n + 1


def test_a_live_server_still_raises():
    env = _Env(exits=False)
    with pytest.raises(ProcessLookupError):
        asyncio.run(guard._patched_stop(_harbor_stop)(env, True))
    assert not env.cleaned and env.calls == 1


def test_other_errors_are_not_swallowed():
    async def boom(self, delete):
        raise RuntimeError("x")

    with pytest.raises(RuntimeError):
        asyncio.run(guard._patched_stop(boom)(_Env(exits=True), True))


def test_real_asyncio_raises_after_exit():
    """The premise: asyncio's ``kill`` on a reaped process raises, and ``returncode`` is set by then."""
    async def go():
        p = await asyncio.create_subprocess_exec("true")
        await p.wait()
        await asyncio.sleep(0.05)
        with pytest.raises(ProcessLookupError):
            p.kill()
        return p.returncode

    assert asyncio.run(go()) == 0
