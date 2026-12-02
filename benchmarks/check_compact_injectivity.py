"""Deterministic collision witnesses. A finite search can refute injectivity."""
import argparse
from io import StringIO
import json
from pathlib import Path

import torch
from compact_validation import compact_inputs
from generic_xcsp.compact_graph import InexactRealError, from_terms, from_xcsp


def input_graph(domain, kind, bound):
    return from_xcsp(StringIO(
        f'<instance><variables><var id="x" type="{kind}">{domain}</var></variables>'
        f'<constraints><intension>eq(x,{bound})</intension></constraints></instance>'))


def graph_fields(g):
    return {k: v for k, v in g.to_dict().items() if k != "y"}


def model_fields(g):
    g.y = torch.zeros(1)  # Use the identical dummy target when invoking the collator.
    return {k: v for k, v in compact_inputs([g]).items() if k != "y"}


def differing_fields(a, b):
    keys = sorted(set(a) | set(b))
    return [k for k in keys if k not in a or k not in b or
            (not torch.equal(a[k], b[k]) if torch.is_tensor(a[k]) else a[k] != b[k])]


def audit():
    domains = {"x": ("int", "0..3")}
    cases = [
        ("affine operator nesting",
         [from_terms(domains, [p]) for p in ("eq(x,1)", "eq(add(x,1),2)")], [True, True]),
        ("adjacent integer bounds",
         [input_graph(2**24, "int", n) for n in (2**24, 2**24+1)], [True, False]),
    ]
    real_case = "adjacent integer-valued real domains"
    exact = input_graph(2**53, "real", 2**53)
    findings = []
    try:
        adjacent = input_graph(2**53 + 1, "real", 2**53)
    except InexactRealError as error:
        findings.append(dict(case=real_case, satisfiable=[True, False], rejected=str(error), collision=False))
    else:
        cases.append((real_case, [exact, adjacent], [True, False]))
    for name, graphs, feasible in cases:
        raw = differing_fields(*map(graph_fields, graphs))
        packed = differing_fields(*map(model_fields, graphs))
        findings.append(dict(case=name, satisfiable=feasible, graph_differences=raw,
                             model_input_differences=packed, collision=(not raw or not packed)))
    return dict(certified=False, collision_found=any(row["collision"] for row in findings), cases=findings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit()
    output = json.dumps(result, indent=2)
    print(output)
    if args.output:
        args.output.write_text(output+"\n")
    raise SystemExit(1 if result["collision_found"] else 0)
