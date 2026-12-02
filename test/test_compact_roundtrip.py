"""Left-inverse checks on bounded model languages and regressions at source ingestion."""
from decimal import Decimal
from io import StringIO
from itertools import combinations, combinations_with_replacement, permutations, product
from xml.etree import ElementTree as ET

import pytest

from generic_xcsp.compact_graph import InexactRealError, OPERATIONS, ROLE, decode_payloads, edge_fields, from_xcsp
from generic_xcsp.variable_parsing import parse_all_variables, parse_arg_variables
from benchmarks.compact_validation import assignments, graph_semantics


# Different domains identify the two variables under *any* attributed graph isomorphism.
# The decoder below never uses their node numbers, declaration order or original names.
DOMAINS = {"x": (0, 1), "y": (2, 3)}
DECLARATIONS = '<var id="x">0 1</var><var id="y">2 3</var>'
COMPARISONS = ("eq", "ne", "lt", "le", "gt", "ge")


def encode(declarations, constraints="", objective=""):
    kind = "COP" if objective else "CSP"
    return from_xcsp(StringIO(
        f'<instance format="XCSP3" type="{kind}"><variables>{declarations}</variables>'
        f'<constraints>{constraints}</constraints>{objective}</instance>'
    ))


def read_single_factor(graph):
    """Read the logical record in our two-variable grammar; fail on unexpected semantics."""
    payloads = decode_payloads(graph)
    weights, slots = edge_fields(graph)
    ops = [OPERATIONS[op] for op in graph.op.tolist()]
    owner, = [i for i, op in enumerate(ops) if op not in {"int", "domain"}]
    assert not graph.default_transform.any() and not graph.transform.any()
    assert not graph.named_default_index.numel()
    variables = {}
    arguments = []
    rhs = []
    domain_edges = zip(graph.edge_index.T.tolist(), graph.role.tolist())
    for (src, dst), role in domain_edges:
        if ROLE[role] == "domain":
            assert ops[src] == "domain" and ops[dst] == "int" and dst not in variables
            values = {value for row in payloads[src] for value in range(row[0], row[-1] + 1)}
            name, = [name for name, domain in DOMAINS.items() if values == set(domain)]
            variables[dst] = name
    assert len(variables) == ops.count("int") == 2 and set(variables.values()) == set(DOMAINS)
    for i, (src, dst) in enumerate(graph.edge_index.T.tolist()):
        role = ROLE[int(graph.role[i])]
        if role == "domain":
            continue
        assert dst == owner and src in variables
        weight, slot = int(weights[i]), int(slots[i])
        if role == "rhs":
            assert not rhs and weight == 1 and slot == -1
            rhs.append(variables[src])
        else:
            assert role == "arg"
            arguments.append((variables[src], weight, slot))
    op = ops[owner]
    if op in {"supports", "conflicts"}:
        assert not rhs and all(w == 1 for _, w, _ in arguments)
        ordered = sorted((slot, var) for var, _, slot in arguments)
        assert [slot for slot, _ in ordered] == list(range(len(ordered)))
        return op, tuple(var for _, var in ordered), tuple(sorted(payloads[owner]))
    assert all(slot == -1 for _, _, slot in arguments)
    terms = tuple(sorted((var, w) for var, w, _ in arguments))
    if op in {"minimize", "maximize"}:
        assert not rhs and owner not in payloads
        return op, terms
    assert op.startswith("sum_") and op[4:] in COMPARISONS
    if rhs:
        assert owner not in payloads
        bound, = rhs
    else:
        (bound,), = payloads[owner]
    return op[4:], terms, bound


@pytest.mark.parametrize("comparison", COMPARISONS)
def test_bounded_weighted_rows_have_a_left_inverse(comparison):
    # All unordered pairs of signed occurrences, including parallel edges; literal and variable bounds.
    occurrences = product(DOMAINS, (-1, 0, 1, 2))
    for terms in combinations_with_replacement(occurrences, 2):
        scope = " ".join(v for v, _ in terms)
        coeffs = " ".join(str(w) for _, w in terms)
        for bound in (-1, 2, "x", "y"):
            expected = (comparison, terms, bound)
            row = (f"<sum><list>{scope}</list><coeffs>{coeffs}</coeffs>"
                   f"<condition>({comparison},{bound})</condition></sum>")
            assert read_single_factor(encode(DECLARATIONS, row)) == expected


@pytest.mark.parametrize("polarity", ["supports", "conflicts"])
@pytest.mark.parametrize("scope", [("x", "y"), ("y", "x")])
def test_bounded_tables_have_a_left_inverse(scope, polarity):
    cells = list(product(*(DOMAINS[name] for name in scope)))
    for count in range(1, len(cells) + 1):
        for rows in combinations(cells, count):
            literals = "".join(f"({a},{b})" for a, b in rows)
            table = (f"<extension><list>{' '.join(scope)}</list>"
                     f"<{polarity}>{literals}</{polarity}></extension>")
            assert read_single_factor(encode(DECLARATIONS, table)) == (polarity, scope, rows)


@pytest.mark.parametrize("sense", ["minimize", "maximize"])
def test_bounded_linear_objectives_have_a_left_inverse(sense):
    for wx, wy in product((-1, 0, 1, 2), repeat=2):
        objective = (f'<objectives><{sense} type="sum"><list>x y</list>'
                     f'<coeffs>{wx} {wy}</coeffs></{sense}></objectives>')
        assert read_single_factor(encode(DECLARATIONS, objective=objective)) == (
            sense, (("x", wx), ("y", wy))
        )


def test_equivalent_affine_sources_recover_the_same_normalized_record():
    expected = ("le", (("x", 2), ("y", 1)), 3)
    for source in ('<intension>le(add(mul(2,x),y,5),8)</intension>',
                   '<sum><list>x y</list><coeffs>2 1</coeffs><condition>(le,3)</condition></sum>'):
        assert read_single_factor(encode(DECLARATIONS, source)) == expected


@pytest.mark.parametrize("reverse", [False, True], ids=["forward", "reordered"])
def test_shared_wildcard_table_rebinding_agrees_on_every_assignment(reverse):
    domain = (1, 3, 5, 7)
    grid = assignments([domain] * 3)
    # (7, *) matches every second value. The first column also equals the variable domain.
    def matches(u, v):
        return u == 7 or v == u + 2

    expected = {(x, y, z) for x, y, z in product(domain, repeat=3)
                if matches(x, y) and not matches(y, z)}
    names = ("z", "y", "x") if reverse else ("x", "y", "z")
    declarations = "".join(f'<var id="{v}">1 3 5 7</var>' for v in names)
    literals = "(7,*)(5,7)(3,5)(1,3)" if reverse else "(1,3)(3,5)(5,7)(7,*)"
    tables = [f"<extension><list>x y</list><supports>{literals}</supports></extension>",
              f"<extension><list>y z</list><conflicts>{literals}</conflicts></extension>"]
    graph = encode(declarations, "".join(reversed(tables) if reverse else tables))
    mask, _ = graph_semantics(graph, grid, [domain] * 3)
    # The graph need only recover a single consistent renaming across both scopes.
    solutions = grid[mask]
    assert any({tuple(row) for row in solutions[:, order]} == expected
               for order in permutations(range(3)))


@pytest.mark.parametrize("origin", [None, 0, 1], ids=["default", "zero", "one"])
def test_array_origin_preserves_solution_count(origin):
    attribute = "" if origin is None else f' startIndex="{origin}"'
    declarations = f'<array id="x" size="[2]"{attribute}>0 1</array>'
    constraints = ('<sum><list>x[]</list><coeffs>1 2</coeffs><condition>(eq,2)</condition></sum>'
                   '<intension>eq(x[1],1)</intension>')
    graph = encode(declarations, constraints)

    domains = [(0, 1), (0, 1)]
    # A solution count is invariant even if a fixed parser numbers these two variables differently.
    position = 1 - (origin or 0)
    expected = sum(u + 2 * v == 2 and (u, v)[position] == 1 for u, v in product(*domains))
    mask, _ = graph_semantics(graph, assignments(domains), domains)
    assert int(mask.sum()) == expected, f"startIndex={origin}, expected {expected} solutions"


@pytest.mark.parametrize("start", [-2, 0, 1, 5])
def test_origin_in_multidimensional_declarations_slices_and_overrides(start):
    a, b, c = start, start + 1, start + 2
    declarations = (f'<array id="x" size="[2][3]" startIndex="{start}">'
                    f'<domain for="x[{a}][{b}..{c}]">7</domain>'
                    f'<domain for="x[{b}][]">8</domain>'
                    '<domain for="others">9</domain></array>')
    variables = parse_all_variables([ET.fromstring(f"<variables>{declarations}</variables>")])
    names = [f"x[{i}][{j}]" for i in (a, b) for j in (a, b, c)]
    assert parse_arg_variables("x[][]", variables) == names
    assert parse_arg_variables(f"x[][{b}..{c}] x[{a}][{a}]", variables) == [
        names[1], names[2], names[4], names[5], names[0]
    ]
    assert {name: v.domain for name, v in variables.array_variables["x"].variables.items()} == dict(
        zip(names, ([9], [7], [7], [8], [8], [8]))
    )
    # An independently calculated total tests the same bindings through the graph entry point.
    constraints = (f'<sum><list>x[][{b}..{c}] x[{a}][{a}]</list><coeffs>1 2 4 8 16</coeffs>'
                   '<condition>(eq,261)</condition></sum>')
    graph = encode(declarations, constraints)
    payloads = decode_payloads(graph)
    entries = graph.edge_index.T.tolist()
    values = {v: payloads[d][0][0] for (d, v), r in zip(entries, graph.role.tolist()) if ROLE[r] == "domain"}
    weights, _ = edge_fields(graph)
    total = sum(values[v] * int(w) for (v, _), r, w in zip(entries, graph.role.tolist(), weights) if ROLE[r] == "arg")
    assert total == 261


def test_out_of_range_override_cannot_wrap_to_last_coordinate():
    with pytest.raises(ValueError, match="outside"):
        encode('<array id="x" size="[2]" startIndex="1"><domain for="x[0]">3</domain>'
               '<domain for="others">1</domain></array>')


def test_adjacent_real_singletons_at_binary64_boundary():
    def singleton(value):
        return encode(f'<var id="x" type="real">{value}</var>', f'<intension>eq(x,{2**53})</intension>')

    graph = singleton(2**53)
    owner, = [i for i, op in enumerate(graph.op.tolist()) if OPERATIONS[op] == "domain"]
    assert decode_payloads(graph)[owner] == [(2**53,)]
    with pytest.raises(InexactRealError, match=str(2**53 + 1)):
        singleton(2**53 + 1)


@pytest.mark.parametrize(("declarations", "constraint"), [
    ('<var id="x" type="real">0..{v}</var>', ''),
    ('<var id="x" type="real">{v}..2</var>', ''),
    (DECLARATIONS, '<intension>eq(x,{v})</intension>'),
    (DECLARATIONS, '<sum><list>x y</list><condition>(le,{v})</condition></sum>'),
    (DECLARATIONS, '<extension><list>x y</list><supports>(0,{v})</supports></extension>'),
    (DECLARATIONS, '<element><list>{v} 1</list><index>x</index><value>y</value></element>'),
], ids=["upper-endpoint", "lower-endpoint", "constant", "bound", "table-cell", "element"])
def test_real_source_fields_store_the_exact_decimal_or_reject_it(declarations, constraint):
    def model(token):
        return encode(declarations.format(v=token), constraint.format(v=token))

    for token in ("0.5", "0.125"):
        payloads = decode_payloads(model(token))
        assert any(isinstance(cell, float) and Decimal.from_float(cell) == Decimal(token)
                   for rows in payloads.values() for row in rows for cell in row)
    for token in ("0.1", "1e-1000", "1e1000"):
        with pytest.raises(InexactRealError, match=token):
            model(token)


@pytest.mark.parametrize("expanded", [False, True])
def test_exact_long_decimal_survives_table_materialization(expanded):
    # The exact decimal spelling of this binary64 is longer than Python's float display.
    token = str(Decimal.from_float(0.1))
    source = (f'<instance><variables>{DECLARATIONS}</variables><constraints><extension><list>x y</list>'
              f'<supports>(0,{token})</supports></extension></constraints></instance>')
    graph = from_xcsp(StringIO(source), expanded=expanded)
    assert any(isinstance(cell, float) and Decimal.from_float(cell) == Decimal(token)
               for rows in decode_payloads(graph).values() for row in rows for cell in row)
