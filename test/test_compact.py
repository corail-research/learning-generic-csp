import io
from itertools import product

import torch
from torch_geometric.data import Batch

from generic_xcsp.compact_graph import (OP, ROLE, UNARY, decode_payloads, edge_fields,
                                       from_clauses, from_dimacs, from_xcsp)
from generic_xcsp.compact_model import CompactGNN
from models.decision_tsp.xml_extension_generator import create_xml_instance


def xml(constraints, domain="-3..3", objective=""):
    return io.StringIO(f"""<instance><variables><var id="x">{domain}</var><var id="y">{domain}</var>
    <var id="z">{domain}</var></variables><constraints>{constraints}</constraints>{objective}</instance>""")


def operands(graph, name):
    node, = torch.where(graph.op == OP[name])[0].tolist()
    src, dst = graph.edge_index
    match = dst == node
    weights, slots = edge_fields(graph)
    return node, src[match], weights[match], slots[match]


def test_affine_truth_table_and_large_exact_numbers():
    graph = from_xcsp(xml("<intension>eq(add(mul(2,x),mul(3,y)),mul(4,z))</intension>"))
    node, src, weights, _ = operands(graph, "sum_eq")
    assert weights.tolist() == [2, 3, -4]
    assert decode_payloads(graph)[node] == [(0,)]
    variables = torch.where(graph.op == OP["int"])[0].tolist()
    for x, y, z in product(range(-3, 4), repeat=3):
        env = dict(zip(variables, (x, y, z)))
        assert (sum(env[v] * w for v, w in zip(src.tolist(), weights.tolist())) == 0) == (2*x + 3*y == 4*z)
    n = 2**53 + 1
    graph = from_xcsp(xml(f"<sum><list>x y</list><coeffs>{n} -1</coeffs><condition>(ge,-{n})</condition></sum>", f"0..{n}"))
    node, _, weights, _ = operands(graph, "sum_ge")
    assert weights.tolist() == [n, -1]
    assert decode_payloads(graph)[node] == [(-n,)]
    assert (0, n) in next(iter(decode_payloads(graph).values()))


def test_occurrence_roles_defaults_and_shared_products():
    graph = from_xcsp(xml("<allDifferent>abs(x) abs(y) abs(z)</allDifferent><intension>lt(mul(x,y),mul(x,y))</intension>"))
    node, *_ = operands(graph, "allDifferent")
    assert graph.default_transform[node] == UNARY.index("abs")
    _, src, _, slots = operands(graph, "lt")
    assert src[0] == src[1] and slots.tolist() == [0, 1]
    assert (graph.op == OP["mul"]).sum() == 1
    graph = from_xcsp(xml("<element><list startIndex='1'>x x y</list><index>z</index><value>x</value></element>"))
    node, src, _, slots = operands(graph, "element")
    assert slots.tolist() == [1, 2, 3, -1, -1] and src[0] == src[1]
    assert graph.role[graph.edge_index[1] == node].tolist() == [0, 0, 0, ROLE.index("index"), ROLE.index("result")]


def test_table_polarity_wildcards_group_binding():
    graph = from_xcsp(xml("<group><extension><list>%0 %1</list><conflicts>(*,0)(1,*)</conflicts></extension><args>y x</args><args>x z</args></group>"))
    owners = torch.where(graph.op == OP["conflicts"])[0].tolist()
    assert len(owners) == 2
    assert (graph.role == ROLE.index("relation")).sum() == 1
    assert all(decode_payloads(graph)[node] == [(None, 0), (1, None)] for node in owners)


def test_signed_dimacs_with_unused_variables_and_empty_clause(tmp_path):
    path = tmp_path / "sample.cnf"
    path.write_text("c example\np cnf 7 3\n-4 2\n0 0\n2 -2 2 0\n")
    graph = from_dimacs(path)
    assert (graph.op == OP["int"]).sum() == 7
    clauses = torch.where(graph.op == OP["or"])[0]
    assert [int((graph.edge_index[1] == node).sum()) for node in clauses] == [2, 0, 3]
    assert graph.transform[graph.edge_index[1] == clauses[-1]].tolist() == [0, UNARY.index("not"), 0]


def test_lookup_round_trip_and_mixed_batch_gradients(tmp_path):
    n = 7
    path = tmp_path / "tsp.xml"
    matrix = [[i*n + j + 0.25 for j in range(n)] for i in range(n)]
    create_xml_instance(matrix, 10., path)
    graph, negative = from_xcsp(path, 0.02)
    assert graph.literal_ids.numel() > 0
    decoded = decode_payloads(graph)
    for i, node in enumerate(torch.where(graph.op == OP["supports"])[0].tolist()):
        assert dict(decoded[node]) == {j: max(matrix[i][j], matrix[j][i]) for j in range(n) if j != i}
    projected = graph.edge_index[:, graph.role == ROLE.index("projection")].T.tolist()
    assert len(projected) == n
    for table, domain in projected:
        assert decoded[domain] == sorted({(v,) for _, v in decoded[table]})
    assert graph.y.item() == 1 and negative.y.item() == 0
    path.write_text(path.read_text().replace("(1,7.25)", "(1,7.5)", 1))
    perturbed = from_xcsp(path)
    first_table = torch.where(perturbed.op == OP["supports"])[0][0].item()
    assert dict(decode_payloads(perturbed)[first_table])[1] == 7.5
    equation = from_xcsp(xml("<sum><list>x x y</list><coeffs>1 131 -3</coeffs><condition>(le,z)</condition></sum>"))
    sat = from_clauses(3, [[1,-2],[2,3]])
    for g in (sat, equation):
        g.y = torch.tensor([1.])
    batch = Batch.from_data_list([sat, graph, equation, negative])
    for field in (0, 1):
        assert torch.equal(edge_fields(batch)[field], torch.cat([edge_fields(g)[field] for g in (sat,graph,equation,negative)]))
    torch.manual_seed(42)
    model = CompactGNN(16, 2)
    pred = model(batch)
    separate = torch.cat([model(Batch.from_data_list([g])) for g in (sat,graph,equation,negative)])
    torch.testing.assert_close(pred, separate, atol=1e-5, rtol=1e-5)
    torch.nn.functional.binary_cross_entropy_with_logits(pred, batch.y).backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_expanded_graph_and_semantic_changes_reach_model():
    def build(a, expanded=False):
        return from_xcsp(xml(f"<sum><list>x y</list><coeffs>{a} 3</coeffs><condition>(eq,2)</condition></sum>"), expanded=expanded)
    g = build(2)
    assert build(2, True).num_nodes == g.num_nodes + 2
    torch.manual_seed(42)
    model = CompactGNN(16, 2)
    assert not torch.isclose(model(g), model(build(-2))).item()



def test_parallel_binary_constraints_and_orientation():
    graph = from_xcsp(xml("<intension>lt(x,y)</intension><intension>gt(y,x)</intension>"
                          "<intension>ne(x,y)</intension><intension>ne(x,y)</intension>"))
    a, b = graph.edge_index[:, graph.role == ROLE.index("binary_lt")].flatten().tolist()
    assert graph.edge_index[:, graph.role == ROLE.index("binary_gt")].flatten().tolist() == [b, a]
    assert graph.edge_index[:, graph.role == ROLE.index("binary_ne")].T.tolist() == [[a, b], [a, b]]


def test_distinct_domain_overrides_and_default():
    raw = """<instance><variables><array id="x" size="[3]"><domain for="others">0..2</domain>
    <domain for="x[1]">7</domain></array></variables><constraints><allDifferent>x[]</allDifferent>
    </constraints></instance>"""
    graph = from_xcsp(io.StringIO(raw))
    payloads = decode_payloads(graph)
    domains = {v: payloads[d] for d, v in graph.edge_index[:, graph.role == ROLE.index("domain")].T.tolist()}
    assert list(domains.values()).count([(0, 2)]) == 2
    assert list(domains.values()).count([(7,)]) == 1


def test_neural_table_encoder_preserves_column_pairings():
    torch.manual_seed(5)
    model = CompactGNN(16, 2)
    def table(text):
        return from_xcsp(xml(f"<extension><list>x y</list><supports>{text}</supports></extension>"))
    first = model(table("(1,2)(2,1)"))
    permuted_rows = model(table("(2,1)(1,2)"))
    different_pairs = model(table("(1,1)(2,2)"))
    torch.testing.assert_close(first, permuted_rows)
    assert not torch.equal(first, different_pairs)


def test_empty_dimacs_has_a_graph_level_prediction():
    satisfiable = from_clauses(0, [], 1)
    unsatisfiable = from_clauses(0, [[]], 0)
    assert satisfiable.op.tolist() == [OP["and"]]
    assert unsatisfiable.op.tolist() == [OP["or"]]
    assert CompactGNN(16, 2)(Batch.from_data_list([satisfiable, unsatisfiable])).shape == (2,)


def test_named_calls_preserve_spelling_slots_multiplicity_and_uniform_transform():
    formula = "<intension>eligible(rate(x),rate(y),rate(x))</intension>"
    graph = from_xcsp(xml(formula))
    payloads = decode_payloads(graph)
    symbol, parent = graph.named_default_index[:, 0].tolist()
    assert bytes(payloads[symbol][0]) == b"rate"
    assert bytes(payloads[parent][0]) == b"eligible"
    src, dst = graph.edge_index
    inputs = src[dst == parent].tolist()
    assert inputs[0] == inputs[2] and inputs[0] != inputs[1]
    assert edge_fields(graph)[1][dst == parent].tolist() == [0, 1, 2]
    explicit = from_xcsp(xml(formula), expanded=True)
    assert explicit.num_nodes > graph.num_nodes
    other = from_xcsp(xml("<intension>eligible(rate(x),cost(y),rate(x))</intension>"))
    assert other.named_default_index.numel() == 0
    spellings = [bytes(decode_payloads(other)[node][0]) for node in torch.where(other.op == OP["named_call"])[0].tolist()]
    assert sorted(spellings) == [b"cost", b"eligible", b"rate"]
    model = CompactGNN(16, 2)
    mixed = Batch.from_data_list([other, graph, explicit])
    torch.testing.assert_close(model(mixed), torch.cat([model(g) for g in (other,graph,explicit)]),
                               atol=1e-5, rtol=1e-5)


def test_ternary_relation_round_trips_for_irregular_domains():
    # A compatibility table over three distinct, sparsely numbered catalogs.
    rows = [(machine, shift, skill) for machine in (-8, 21, 92)
            for shift in (3, 6) for skill in (117, 299) if (machine + shift + skill) % 3]
    tuples = "".join(f"({a},{b},{c})" for a,b,c in rows)
    text = f"""<instance><variables><var id="machine">-8 21 92</var><var id="shift">3 6</var>
        <var id="skill">117 299</var></variables><constraints><extension><list>machine shift skill</list>
        <supports>{tuples}</supports></extension></constraints></instance>"""
    graph = from_xcsp(io.StringIO(text))
    owner, _, _, slots = operands(graph, "supports")
    assert slots.tolist() == [0, 1, 2]
    assert decode_payloads(graph)[owner] == rows
    assert graph.literal_ids.numel() > 0


def test_numeric_dictionary_is_lossless_and_cost_sensitive():
    from generic_xcsp.compact_graph import literal_cells, pack_numbers, store_literals
    from torch_geometric.data import Data
    repeated = [None, 0, 0.0, -0.0, 2**53 + 1] * 70
    unique = list(range(500, 648))
    graphs = []
    for values in (unique, repeated):
        graph = Data(num_nodes=1)
        store_literals(graph, values)
        graphs.append(graph)
    assert not graphs[0].literal_ids.numel() and graphs[1].literal_ids.numel()
    assert graphs[1].literal_layout.tolist() == [[5, len(repeated)]]
    batch = Batch.from_data_list(graphs)
    want = pack_numbers(unique + repeated)
    assert all(torch.equal(a,b) for a,b in zip(literal_cells(batch),want))


def test_problem_independent_entry_point_on_two_job_scheduling():
    from generic_xcsp.compact_graph import from_terms
    domains = {"s1": ("int", "0..4"), "s2": ("int", "0..4")}
    graph = from_terms(domains, ["or(le(add(s1,2),s2),le(add(s2,3),s1))"],
                       objective=("minimize", "max(add(s1,2),add(s2,3))"))
    src, dst = graph.edge_index
    _, slots = edge_fields(graph)
    payloads = decode_payloads(graph)
    variables = torch.where(graph.op == OP["int"])[0].tolist()
    def evaluate(node, env):
        kind = graph.op[node].item()
        if kind == OP["int"]:
            return env[node]
        if kind == OP["constant"]:
            return payloads[node][0][0]
        edges = torch.where((dst == node) & (graph.role == ROLE.index("arg")))[0]
        inputs = [evaluate(src[i].item(), env) for i in sorted(edges.tolist(), key=lambda i: slots[i].item())]
        if kind == OP["add"]:
            return sum(inputs)
        if kind == OP["le"]:
            return inputs[0] <= inputs[1]
        if kind == OP["or"]:
            return any(inputs)
        if kind == OP["named_call"] and bytes(payloads[node][0]) == b"max":
            return max(inputs)
        assert kind == OP["minimize"] and len(inputs) == 1
        return inputs[0]
    predicate, = torch.where(graph.op == OP["or"])[0].tolist()
    objective, = torch.where(graph.op == OP["minimize"])[0].tolist()
    for a, b in product(range(5), repeat=2):
        env = dict(zip(variables, (a, b)))
        assert evaluate(predicate, env) == (a + 2 <= b or b + 3 <= a)
        assert evaluate(objective, env) == max(a + 2, b + 3)


def test_previous_triangle_storage_is_readable_without_changing_saved_graph():
    from generic_xcsp.compact_graph import literal_cells, pack_numbers, upgrade_compact_graph
    g = from_xcsp(xml("<extension><list>x y</list><supports>(1,1.25)</supports></extension>"
                      "<extension><list>y z</list><supports>(0,1.25)</supports></extension>"))
    old = g.clone()
    refs = torch.where(g.op == OP["supports"])[0]
    old.matrix_index, old.matrix_size = refs, torch.tensor([2])
    old.upper_words, old.upper_kinds = pack_numbers([1.25])
    plain = ~torch.isin(g.payload_index, refs)
    old.payload_index, old.shapes = g.payload_index[plain], g.shapes[plain]
    index = torch.repeat_interleave(plain, g.shapes.long().prod(1))
    words, kinds = literal_cells(g)
    old.words, old.kinds = words[index], kinds[index]
    for key in ("literal_ids", "literal_layout", "named_default_index"):
        del old[key]
    assert decode_payloads(upgrade_compact_graph(old)) == decode_payloads(g)
    assert "upper_words" in old and "literal_ids" not in old
    model = CompactGNN(16, 2)
    torch.testing.assert_close(model(old), model(g))
