"""bm.evo2_meta: the sequences.jsonl builder, and the refusal that would have caught a silent no-op.

What happened without it: `fe-bptdna-pick` failed with "Evo2 embedding missing from cache", a cache
job was pointed at `datasets/bm-regcomp-atoms-pick/_meta` -- which holds `index.jsonl` and
`payload.jsonl` but NO `sequences.jsonl` -- and `serving.evo2_cache` reported "0 sequences to encode"
and exited COMPLETED in 36 seconds. A missing input read as "nothing to do", so the job looked like a
success while the split stayed blocked. The guard here is `write()` refusing to produce an empty
file, plus `dna_sequences()` raising on a dataset that was never generated.
"""
import hashlib
import json

import pytest

from dnaharness.bm import evo2_meta as M


def _payload(root, name, rows):
    d = root / "datasets" / name / "_meta"
    d.mkdir(parents=True)
    (d / "payload.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return d


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "ROOT", tmp_path)
    monkeypatch.setattr(M, "CACHES", {"blocked": tmp_path / "evo2_cache",
                                      "official": tmp_path / "evo2_cache_te"})
    monkeypatch.setattr(M, "DEFAULT_OUT", tmp_path / "meta")
    monkeypatch.setattr(M, "dataset_payload",
                        lambda n: tmp_path / "datasets" / n / "_meta" / "payload.jsonl")
    return tmp_path


def test_refuses_to_write_an_empty_file(root):
    """THE guard. An empty sequences.jsonl makes the cache job print '0 sequences to encode' and exit
    0, which is indistinguishable from success."""
    with pytest.raises(ValueError, match="refusing to write an empty"):
        M.write({}, root / "meta")
    assert not (root / "meta" / "sequences.jsonl").exists()


def test_raises_on_a_dataset_whose_tasks_were_never_generated(root):
    with pytest.raises(FileNotFoundError, match="generate the tasks first"):
        M.dna_sequences(["bm-does-not-exist"])


def test_extracts_dna_rows_and_skips_everything_else(root):
    _payload(root, "ds", [
        {"kind": "dna", "sequence": "ACGT", "role": "A"},
        {"kind": "protein", "sequence": "MLEG", "role": "A"},     # a protein is not an Evo2 input
        {"kind": "dna", "role": "B"},                             # no sequence at all
        {"kind": "dna", "sequence": "TTTT", "role": "B"},
    ])
    seqs = M.dna_sequences(["ds"])
    assert sorted(seqs.values()) == ["ACGT", "TTTT"]


def test_keys_are_the_sha256_the_cache_uses_as_its_filename(root):
    """`serving.evo2_cache.iter_sequences` asserts sha256(seq) == sha and writes <sha>.pt, so a
    mismatch here would either crash the job or silently cache under the wrong name."""
    _payload(root, "ds", [{"kind": "dna", "sequence": "ACGTACGT"}])
    (sha, seq), = M.dna_sequences(["ds"]).items()
    assert sha == hashlib.sha256(seq.encode()).hexdigest()


def test_deduplicates_a_sequence_reused_across_items(root):
    """An element appears in every item that uses it; the cache is keyed by content, so it must be
    encoded once."""
    _payload(root, "ds", [{"kind": "dna", "sequence": "ACGT"}] * 7)
    assert len(M.dna_sequences(["ds"])) == 1


def test_falls_back_to_the_element_field(root):
    _payload(root, "ds", [{"kind": "dna", "element": "GGCC"}])
    assert list(M.dna_sequences(["ds"]).values()) == ["GGCC"]


def test_merge_keeps_the_existing_store(root):
    """The existing store is what every earlier cache run was built from. Replacing it with only a
    new split's sequences would make a later re-run look like it had nothing to do for the rest."""
    out = root / "meta"
    out.mkdir()
    old = hashlib.sha256(b"AAAA").hexdigest()
    (out / "sequences.jsonl").write_text(json.dumps({"sha": old, "seq": "AAAA"}) + "\n")
    new = {hashlib.sha256(b"CCCC").hexdigest(): "CCCC"}
    M.write(new, out)
    got = {json.loads(l)["sha"] for l in (out / "sequences.jsonl").read_text().splitlines()}
    assert got == {old} | set(new)


def test_no_merge_replaces_the_store(root):
    out = root / "meta"
    out.mkdir()
    (out / "sequences.jsonl").write_text(
        json.dumps({"sha": hashlib.sha256(b"AAAA").hexdigest(), "seq": "AAAA"}) + "\n")
    new = {hashlib.sha256(b"CCCC").hexdigest(): "CCCC"}
    M.write(new, out, merge=False)
    assert {json.loads(l)["sha"] for l in (out / "sequences.jsonl").read_text().splitlines()} \
        == set(new)


def test_coverage_counts_each_cache_separately(root):
    """An arm reads one cache, so a sequence present in the other is still missing for that arm."""
    a, b = hashlib.sha256(b"A").hexdigest(), hashlib.sha256(b"B").hexdigest()
    (root / "evo2_cache").mkdir()
    (root / "evo2_cache_te").mkdir()
    (root / "evo2_cache" / f"{a}.pt").write_bytes(b"x")
    rep = M.coverage([a, b])
    assert rep["blocked"] == {"have": 1, "missing": 1, "dir": str(root / "evo2_cache")}
    assert rep["official"]["have"] == 0 and rep["official"]["missing"] == 2


def test_written_lines_round_trip_through_the_cache_reader(root):
    """Mirrors `serving.evo2_cache.iter_sequences`: one JSON object per line with `sha` and `seq`."""
    _payload(root, "ds", [{"kind": "dna", "sequence": "ACGTACGTAC"}])
    p = M.write(M.dna_sequences(["ds"]), root / "meta")
    for line in p.read_text().splitlines():
        r = json.loads(line)
        assert set(r) == {"sha", "seq"}
        assert hashlib.sha256(r["seq"].encode()).hexdigest() == r["sha"]
