from io import StringIO

import torch

from generic_xcsp.compact_graph import from_xcsp, from_terms
from generic_xcsp.compact_model import cell_features, edge_features, exact_channels


def test_exact_numeric_handoff_in_low_precision():
    words = torch.tensor([0, -1, -(2**63), 2**63-1, 16777216, 16777217, 2**53, 2**53+1])
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        octets = (exact_channels(words).to(dtype).float() * 256).to(torch.int64)
        restored = (octets << torch.arange(0, 64, 8)).sum(1)
        assert torch.equal(restored, words)
    weights = torch.tensor([16777216, 16777217])
    slots = torch.tensor([2**53, 2**53+1])
    assert not torch.equal(*edge_features(weights, slots, True))
    # Real 0.0 and integer 0 have the same word and distinct type channels.
    z = torch.zeros(2, dtype=torch.long)
    assert not torch.equal(*cell_features(z, torch.tensor([0,1]), z, True))


def test_sat_and_unsat_large_bounds_have_different_features():
    from benchmarks.compact_validation import compact_inputs
    def make(rhs):
        xml=f'<instance><variables><var id="x">16777216</var></variables><constraints><intension>eq(x,{rhs})</intension></constraints></instance>'
        g=from_xcsp(StringIO(xml))
        g.y=torch.zeros(1)
        return compact_inputs([g])
    yes,no=make(16777216),make(16777217)
    assert torch.equal(yes["edges"],no["edges"])
    assert torch.equal(yes["y"],no["y"])
    assert not torch.equal(yes["words"],no["words"])
    def features(p):
        return cell_features(p["words"],p["kinds"],p["cell_column"],True)
    assert not torch.equal(features(yes),features(no))
