import numpy as np
import pandas as pd

from dnaharness.analysis import evo2_signal as E


def test_positions_chain_overlapping_windows():
    rng = np.random.default_rng(0)
    genome = "".join(rng.choice(list("ACGT"), 6000))
    # three variants at genomic 2000, 2300, 2900 (all mutually overlapping 4 kb windows) + one far away
    starts = [2000, 2300, 2900]
    full = [genome[s - 1500:s + 1500] for s in starts] + ["".join(rng.choice(list("ACGT"), 3000))]
    df = pd.DataFrame({"gene": ["G"] * 4, "full_ref": full, "full_start": [1500] * 4})
    comp, pos = E.positions(df)
    assert comp[0] == comp[1] == comp[2] != comp[3]
    assert pos[1] - pos[0] == 300 and pos[2] - pos[0] == 900


def test_restricted_decode_and_candidates():
    classes = np.array(["a", "b", "c"], dtype=object)
    proba = np.array([[0.1, 0.2, 0.7], [0.6, 0.3, 0.1]])
    assert list(E._decode(classes, proba, [None, None])) == ["c", "a"]
    assert list(E._decode(classes, proba, [{"a", "b"}, {"b"}])) == ["b", "b"]
    y = np.array(["a", "b", "a", "c"], dtype=object)
    text = np.array(["t1", "t1", "t2", "t2"])
    cell = [("t1", "snv"), ("t1", "ins"), ("t2", "snv"), ("t2", "ins")]
    # test rows 2,3: (t2,snv) seen with label a; (t2,ins) unseen -> text t2 labels; t2 unseen -> None
    assert E._candidates([0, 1, 2], [2, 3], text, cell, y) == [{"a"}, {"a"}]
    assert E._candidates([0, 1], [3], text, cell, y) == [None]
