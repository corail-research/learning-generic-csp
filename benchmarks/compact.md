# Compact graph encoding

The encoder stores each variable occurrence as one directed incidence. A coefficient, unary operation or argument position travels with that incidence. Uniform unary operations move to the parent. Bare binary comparisons become edges between variables. Shared domains use intervals or explicit values. Repeated table contents share one static payload, while each constraint has its own state and ordered scope.

The compressor operates on parsed expressions, domains, incidences and rectangular arrays of typed literals. Its rules are hand-designed and run automatically, using arity, operand roles, operator semantics or exact equality tests. For any array payload in the graph, the literal codec compares the bytes for raw words and type tags against the bytes for a dictionary plus indices. It retains the cheaper of these two layouts for the graph. An enumerated domain can refer to an incident table column when their typed value sets match. A table keeps its tuple boundaries, column order, wildcards and polarity. The GNN uses the same row encoder for all payloads.

## Injectivity status

The recovery target is the normalized model up to consistent variable renaming
and the specified algebraic and ordering equivalences. For example, both
`eq(x,1)` and `eq(add(x,1),2)` recover the row `x = 1`.
The source-collision diagnostic in `benchmarks/check_compact_injectivity.py`
reports this deliberate syntax collision and reports any rejection of an inexact
real literal. Its exit status concerns the original source distinctions.

An array declaration's `startIndex` applies in every dimension, including
whole-array references, slices, and domain overrides. The compact encoder reads
real decimal literals exactly before converting them to binary64. It stores
`0.125` and the real singleton `9007199254740992` exactly. It rejects `0.1`
and the real singleton `9007199254740993` with the offending token in the error.
Integer literals on integer paths retain their signed 64-bit storage range.

Run `PYTHONPATH=src:benchmarks python -m pytest -q test/test_compact_roundtrip.py`.
The tests exhaustively recover 956 bounded linear, objective and table records.
Other tests check shared table bindings, declared index origins and exact numeric
ingestion against independent expectations. Extending the recovery guarantee
to a new constructor requires specifying its inverse and checking its composition
with shared variables and other constraints. The pull-request workflow publishes
the **Compact graph round trip** status check for use in branch protection.

## Use

With `src` on `PYTHONPATH`, a single graph can be encoded and evaluated directly.

```python
from generic_xcsp.compact_graph import from_xcsp, from_dimacs, decode_payloads
from generic_xcsp.compact_model import CompactGNN

graph = from_xcsp("instance.xml")
logit = CompactGNN()(graph)
tables_and_domains = decode_payloads(graph)
```

The term interface takes variable domains, a list of predicates and an optional objective. For example, this two-job schedule requires disjoint execution intervals and minimizes the later completion time.

```python
from generic_xcsp.compact_graph import from_terms

schedule = from_terms(
    {"s1": ("int", "0..4"), "s2": ("int", "0..4")},
    ["or(le(add(s1,2),s2),le(add(s2,3),s1))"],
    objective=("minimize", "max(add(s1,2),add(s2,3))"),
)
```

Named functions in this interface have variable, numeric or nested-term arguments. An unfamiliar function preserves its spelling, argument order and multiplicity. When all arguments use the same unary function, the encoding can store one reference to the function on the parent. The meaning of an external function comes from the modeling language or a supplied definition. Encoding its name alone conveys its identity to the model. The construction proves neither that the learner can execute the function nor that it will generalize to a new family.

Supported inputs include DIMACS CNF, XCSP3 integer and finite enumerated real variables, interval domains, integer-weighted linear sums, the parser's arithmetic and logical intensions, single-list allDifferent, indexed element with equality, positive and negative tables, short tuples, and single linear objectives. Numeric storage supports signed int64 and binary64. Graph identity uses variable identities within the instance and canonicalized arithmetic. Original XML names, formatting and algebraic spelling are outside the storage contract.
