"""Compact graph inspection helpers for the source diagnostic and round-trip tests."""


from collections import defaultdict
import itertools
import operator

import numpy as np
import torch
from torch_geometric.data import Batch

from generic_xcsp.compact_graph import OPERATIONS, ROLE, decode_payloads, edge_fields, literal_cells


COMPARE = dict(eq=operator.eq, ne=operator.ne, lt=operator.lt, le=operator.le, gt=operator.gt, ge=operator.ge)


def assignments(domains):
    return np.array(list(itertools.product(*domains)), dtype=np.int64)


def graph_semantics(g, grid, domains):
    """Interpret the tested operators using only PyG tensors and input-column order."""
    payloads = decode_payloads(g)
    weights, slots = edge_fields(g)
    edges = zip(g.edge_index.T.tolist(), g.role.tolist(), weights.tolist(), slots.tolist(), g.transform.tolist())
    children, domain_rows = defaultdict(list), {}
    binary, consumed = [], set()
    for (src, dst), role_id, weight, slot, transform in edges:
        role = ROLE[role_id]
        if role == "domain":
            domain_rows[dst] = payloads[src]
        elif role.startswith("binary_"):
            binary.append((src, dst, role[7:]))
        elif role in ("arg", "rhs", "index", "result"):
            if transform or g.default_transform[dst].item():
                raise AssertionError("Unexpected unary transform in these fixtures")
            consumed.add(src)
            children[dst].append((slot, src, weight, role))
        elif role not in ("relation", "projection"):
            raise AssertionError(f"Unexpected edge role {role}")
    ops = [OPERATIONS[k] for k in g.op.tolist()]
    variables = [i for i, op in enumerate(ops) if op == "int"]
    assert len(variables) == len(domains)
    cache = {}
    for col, node in enumerate(variables):
        values = {v for row in domain_rows[node] for v in range(row[0], row[-1]+1)}
        assert values == set(domains[col])
        cache[node] = grid[:, col]
    def evaluate(node):
        if node in cache:
            return cache[node]
        op = ops[node]
        args = [(evaluate(src) * w) for _, src, w, role in sorted(children[node]) if role == "arg"]
        if op.startswith("sum_"):
            rhs = [evaluate(src) for _,src,_,role in children[node] if role == "rhs"]
            bound = rhs[0] if rhs else payloads[node][0][0]
            result = COMPARE[op[4:]](sum(args), bound)
        elif op in COMPARE:
            result = COMPARE[op](*args)
        elif op in ("supports", "conflicts"):
            found = np.zeros(len(grid), dtype=bool)
            for row in payloads.get(node, []):
                assert len(args) == len(row)
                matches = np.ones(len(grid), dtype=bool)
                for arg, value in zip(args, row):
                    if value is not None:
                        matches &= arg == value
                found |= matches
            result = ~found if op == "conflicts" else found
        elif op == "dist":
            result = np.abs(args[0] - args[1])
        elif op == "element":
            by_role = {r: evaluate(src) for _, src, _, r in children[node] if r in ("index", "result")}
            result = np.zeros(len(grid), dtype=bool)
            for slot, src, _, role in children[node]:
                if role == "arg":
                    result |= (by_role["index"] == slot) & (evaluate(src) == by_role["result"])
        elif op == "allDifferent":
            result = np.all(np.diff(np.sort(np.stack(args),axis=0),axis=0) != 0, axis=0)
        elif op in ("add","minimize"):
            result = sum(args)
        elif op == "scale":
            result = args[0] * payloads[node][0][0]
        elif op == "mod":
            result = args[0] % args[1]
        elif op == "constant":
            result = payloads[node][0][0]
        else:
            raise AssertionError(f"Unexpected operator {op}")
        cache[node] = result
        return result
    mask = np.ones(len(grid), dtype=bool)
    obj = None
    for src, dst, cmp in binary:
        mask &= COMPARE[cmp](evaluate(src), evaluate(dst))
    for node, op in enumerate(ops):
        if op in ("int","domain","constant") or node in consumed:
            continue
        if op == "minimize":
            obj = evaluate(node)
        else:
            mask &= evaluate(node)
    return mask, obj


def compact_inputs(graphs):
    g = Batch.from_data_list(graphs)
    words,kinds = literal_cells(g)
    rows,widths = g.shapes.long().unbind(1)
    owner = torch.repeat_interleave(g.payload_index.long(),rows)
    width = torch.repeat_interleave(widths,rows)
    cell_row = torch.repeat_interleave(torch.arange(len(owner)),width)
    column = torch.arange(len(cell_row))-(width.cumsum(0)-width)[cell_row]
    dynamic = g.role != ROLE.index("relation")
    edges = g.edge_index[:,dynamic]
    defaults = g.default_transform[edges[1].long()]
    weight,slot = edge_fields(g)
    return dict(node=g.op, graph=g.batch.int(), edges=edges.int(),role=g.role[dynamic],
                unary=torch.where(g.transform[dynamic]==0,defaults,g.transform[dynamic]),
                weight=weight[dynamic],slot=slot[dynamic],
                words=words,kinds=kinds,cell_column=column.int(),cell_row=cell_row.int(),row_owner=owner.int(),
                relation=g.edge_index[:,~dynamic].int(),named=g.named_default_index.int(),y=g.y.reshape(-1))
