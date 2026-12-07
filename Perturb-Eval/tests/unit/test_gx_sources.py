"""GX acquisition contracts: HF allow-list downloads (pinned revision, LFS sha256 / git blob, exact User-Agent, no
credentials, frozen selection) and the optional gzip integrity flag for checksum-less GEO files. No network."""

from __future__ import annotations

import gzip
import hashlib
import json
import os

import httpx
import pytest

from perturb_eval.data import sources as S

REV = "a" * 40


def _blob(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _repo(files: dict[str, bytes], lfs: set[str], sha: str = REV, gated=False, lie: dict[str, str] | None = None):
    sib = []
    for fn, data in files.items():
        s = {"rfilename": fn, "blobId": _blob(data), "size": len(data)}
        if fn in lfs:
            s["lfs"] = {"sha256": (lie or {}).get(fn, hashlib.sha256(data).hexdigest()), "size": len(data)}
        sib.append(s)
    return {"id": "org/ds", "sha": sha, "gated": gated, "private": False, "siblings": sib,
            "cardData": {"license": "cc0-1.0"}}


def _client(info: dict, files: dict[str, bytes], log: list):
    def handler(req: httpx.Request) -> httpx.Response:
        log.append(req)
        p = req.url.path
        if p == f"/api/datasets/org/ds/revision/{REV}":
            assert req.url.params.get("blobs") == "true"
            return httpx.Response(200, json=info)
        pre = f"/datasets/org/ds/resolve/{REV}/"
        if p.startswith(pre) and p[len(pre):] in files:
            return httpx.Response(200, content=files[p[len(pre):]])
        return httpx.Response(404)

    return httpx.Client(transport=httpx.MockTransport(handler), headers={"user-agent": S.USER_AGENT},
                        follow_redirects=True)


FILES = {"metadata/a.parquet": b"A" * 1000, "data/train-00000.parquet": b"B" * 3000,
         "data/train-00001.parquet": b"C" * 2000, "README.md": b"# card\n", "data/unwanted.parquet": b"Z" * 9}
LFS = {"metadata/a.parquet", "data/train-00000.parquet", "data/train-00001.parquet", "data/unwanted.parquet"}


def test_hf_files_allow_list_lfs_and_blob_verified(tmp_path):
    log: list = []
    want = ["data/train-00001.parquet", "README.md", "data/train-00000.parquet"]
    entry = {"name": "subset", "method": "hf_dataset_files", "repo": "org/ds", "revision": REV, "files": want,
             "n_files": 3, "files_sha256": S.selection_digest(want), "workers": 2}
    rec = S.acquire_hf_dataset_files(entry, tmp_path, client=_client(_repo(FILES, LFS), FILES, log))
    assert sorted(rec["files"]) == sorted(want) and rec["n_files"] == 3 and rec["bytes"] == 3000 + 2000 + 7
    assert rec["checks"] == {"revision_pinned": True, "bytes": True, "hf_lfs_sha256": True, "git_blob_sha1": True,
                             "selection_frozen": True}
    assert rec["files"]["README.md"]["hf_lfs_sha256"] is None
    assert rec["files"]["data/train-00000.parquet"]["sha256"] == hashlib.sha256(FILES["data/train-00000.parquet"]).hexdigest()
    assert not (tmp_path / "subset" / "data" / "unwanted.parquet").exists()  # never fetched
    assert not any("unwanted" in str(r.url) for r in log)
    for fn in want:
        p = tmp_path / "subset" / fn
        assert p.read_bytes() == FILES[fn] and not os.access(p, os.W_OK) or os.getuid() == 0
    # exact User-Agent, no credentials on every request
    assert all(r.headers["user-agent"] == S.USER_AGENT and "authorization" not in r.headers for r in log)
    # idempotent re-run: only the revision API call, files re-verified from disk
    log2: list = []
    rec2 = S.acquire_hf_dataset_files(entry, tmp_path, client=_client(_repo(FILES, LFS), FILES, log2))
    assert len(log2) == 1 and all("reverified_utc" in v for v in rec2["files"].values())
    assert S._content_id(rec2) == S._content_id(rec)


def test_hf_files_lfs_mismatch_is_hard_stop_and_leaves_nothing(tmp_path):
    info = _repo(FILES, LFS, lie={"data/train-00000.parquet": "0" * 64})
    entry = {"name": "subset", "repo": "org/ds", "revision": REV, "files": ["data/train-00000.parquet"]}
    with pytest.raises(S.SourceHardStop, match="HF LFS"):
        S.acquire_hf_dataset_files(entry, tmp_path, client=_client(info, FILES, []))
    d = tmp_path / "subset" / "data"
    assert not (d / "train-00000.parquet").exists() and not (d / ".train-00000.parquet.part").exists()


@pytest.mark.parametrize("mutate,match", [
    (dict(sha="b" * 40), "pinned"),
    (dict(gated="auto"), "blocked_license"),
])
def test_hf_files_revision_and_gate(tmp_path, mutate, match):
    info = {**_repo(FILES, LFS), **mutate}
    entry = {"name": "s", "repo": "org/ds", "revision": REV, "files": ["README.md"]}
    with pytest.raises(S.SourceHardStop, match=match):
        S.acquire_hf_dataset_files(entry, tmp_path, client=_client(info, FILES, []))


def test_hf_files_selection_is_frozen(tmp_path):
    base = {"name": "s", "repo": "org/ds", "revision": REV}
    cl = _client(_repo(FILES, LFS), FILES, [])
    with pytest.raises(S.SourceHardStop, match="absent"):
        S.acquire_hf_dataset_files({**base, "files": ["data/nope.parquet"]}, tmp_path, client=cl)
    with pytest.raises(S.SourceHardStop, match="digest"):
        S.acquire_hf_dataset_files({**base, "files": ["README.md"], "files_sha256": S.selection_digest(["x"])},
                                   tmp_path, client=cl)
    with pytest.raises(S.SourceHardStop, match="declared"):
        S.acquire_hf_dataset_files({**base, "files": ["README.md"], "n_files": 2}, tmp_path, client=cl)
    for bad in (["README.md", "README.md"], ["../etc/passwd"], []):
        with pytest.raises(S.SourceHardStop):
            S.acquire_hf_dataset_files({**base, "files": bad}, tmp_path, client=cl)
    # order of the allow-list does not change the frozen digest
    assert S.selection_digest(["b", "a"]) == S.selection_digest(["a", "b"])


def test_hf_files_files_from_config(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "CONFIG_DIR", tmp_path)
    (tmp_path / "sel.yaml").write_text(json.dumps({"files": ["metadata/a.parquet"]}))
    entry = {"name": "s", "repo": "org/ds", "revision": REV, "files_from": "sel.yaml"}
    rec = S.acquire_hf_dataset_files(entry, tmp_path / "out", client=_client(_repo(FILES, LFS), FILES, []))
    assert list(rec["files"]) == ["metadata/a.parquet"]


def test_hf_files_unauthorized_is_blocked_not_retried(tmp_path):
    calls = []

    def handler(req):
        calls.append(req)
        if "/api/" in req.url.path:
            return httpx.Response(200, json=_repo(FILES, LFS))
        return httpx.Response(401)

    cl = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(S.SourceHardStop, match="blocked_license"):
        S.acquire_hf_dataset_files({"name": "s", "repo": "org/ds", "revision": REV, "files": ["README.md"]},
                                   tmp_path, client=cl)
    assert len(calls) == 2


# ------------------------------------------------------------------------------------------- gzip integrity flag
def _gz(tmp_path, name, payload: bytes, members: int = 1) -> tuple:
    p = tmp_path / name
    with open(p, "wb") as f:
        for i in range(members):
            f.write(gzip.compress(payload + str(i).encode()))
    return p, sum(len(payload) + len(str(i)) for i in range(members))


def test_gzip_test_accepts_multimember_and_rejects_truncation_and_corruption(tmp_path):
    p, n = _gz(tmp_path, "ok.gz", b"%%MatrixMarket\n1 2 3\n" * 500, members=3)
    assert S.gzip_test(p) == n
    data = p.read_bytes()
    (tmp_path / "trunc.gz").write_bytes(data[:-20])
    with pytest.raises(S.SourceHardStop, match="gzip integrity"):
        S.gzip_test(tmp_path / "trunc.gz")
    bad = bytearray(data)
    bad[-6] ^= 0xFF  # flip a CRC32/ISIZE trailer byte of the last member
    (tmp_path / "crc.gz").write_bytes(bytes(bad))
    with pytest.raises(S.SourceHardStop):
        S.gzip_test(tmp_path / "crc.gz")


def test_gzip_flag_runs_before_finalize_and_on_reverify(tmp_path):
    src, n = _gz(tmp_path, "src.gz", b"x" * 10000)
    dest = tmp_path / "raw"
    dest.mkdir()
    entry = {"name": "f.gz", "origin": str(src), "bytes": src.stat().st_size, "gzip_test": True}
    rec = S.acquire_copy(entry, dest)
    assert rec["checks"] == {"bytes": True, "gzip_test": True} and rec["gzip_uncompressed_bytes"] == n
    again = S.acquire_copy(entry, dest)
    assert again["checks"]["gzip_test"] is True and "reverified_utc" in again
    # a size-correct but corrupt gzip never becomes a finalized raw file
    bad = tmp_path / "bad.gz"
    b = bytearray(src.read_bytes())
    b[-6] ^= 0xFF
    bad.write_bytes(bytes(b))
    with pytest.raises(S.SourceHardStop):
        S.acquire_copy({"name": "g.gz", "origin": str(bad), "bytes": len(b), "gzip_test": True}, dest)
    assert not (dest / "g.gz").exists()
    # without the flag nothing extra is recorded (existing entries unchanged)
    plain = S.acquire_copy({"name": "h.gz", "origin": str(src)}, dest)
    assert "gzip_test" not in plain["checks"] and "gzip_uncompressed_bytes" not in plain
