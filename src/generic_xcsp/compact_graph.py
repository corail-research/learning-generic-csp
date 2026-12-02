"""Compact incidence graphs for XCSP3. Each input occurrence has one directed edge."""
from copy import copy, deepcopy
from decimal import Decimal, InvalidOperation
import re
import struct
import xml.etree.ElementTree as ET

import torch
from torch_geometric.data import Batch, Data

from .intension_utils import IntensionNode, intension_operators, parse_intension_constraint
from .variable_parsing import parse_all_variables, parse_arg_variables

COMPARISONS = ("lt", "le", "eq", "ne", "ge", "gt")
UNARY = ("identity", "abs", "neg", "not")
OPERATIONS = ("int", "real", "domain", "constant", "allDifferent", "supports", "conflicts",
              "element", "minimize", "maximize",
              "tuple", "scale", "wildcard",
              *("sum_" + op for op in COMPARISONS), *sorted(intension_operators), "named_call")
OP = {name: i for i, name in enumerate(OPERATIONS)}
ROLE = ("arg", "rhs", "index", "result", "domain", "projection", "relation", *("binary_" + op for op in COMPARISONS))


class InexactRealError(ValueError):
    """The source value would change when encoded as a binary64 literal."""


def exact_real(text):
    """Read a source real without silently changing its value in binary64 storage."""
    try:
        source = Decimal(text)
    except InvalidOperation as exc:
        raise ValueError(f"Invalid real literal {text!r}") from exc
    if source.is_nan():
        raise ValueError(f"NaN is not a real literal: {text!r}")
    value = float(source)
    if Decimal.from_float(value) != source:
        raise InexactRealError(f"Real literal {text!r} cannot be represented exactly in binary64")
    return value


def number(text):
    try:
        return int(text)
    except ValueError:
        return exact_real(text)


def domain_ranges(text, kind):
    if kind not in ("int", "real"):
        raise ValueError(f"Unsupported domain type {kind}")
    ranges = []
    for token in text.split():
        parts = token.split("..")
        values = [(int if kind == "int" else exact_real)(s) for s in parts]
        lo, hi = values[0], values[-1]
        if len(values) > 2 or lo > hi:
            raise ValueError(f"Invalid domain range {token}")
        ranges.append((lo, hi))
    merged = []
    for lo, hi in sorted(ranges):
        if merged and lo <= merged[-1][1] + (kind == "int"):
            merged[-1] = (merged[-1][0], max(hi, merged[-1][1]))
        else:
            merged.append((lo, hi))
    return tuple(merged)


def integer_tensor(values):
    if not values:
        return torch.empty(0, dtype=torch.int8)
    lo, hi = min(values), max(values)
    for dtype in (torch.int8, torch.int16, torch.int32, torch.int64):
        bounds = torch.iinfo(dtype)
        if bounds.min <= lo and hi <= bounds.max:
            return torch.tensor(values, dtype=dtype)
    raise OverflowError("An exact graph integer exceeds signed int64")


def edge_fields(data):
    """Restore implicit columns after PyG batches graphs with different defaults."""
    counts, weighted, ordered = data.field_layout.long().unbind(1)
    def restore(column, present, default):
        if column.numel() == data.num_edges:
            return column
        full = column.new_full((data.num_edges,), default)
        if column.numel():
            full[torch.repeat_interleave(present.bool(), counts)] = column
        return full
    return restore(data.weight, weighted, 1), restore(data.slot, ordered, -1)


def pack_numbers(values):
    # Type 0 is signed int64, 1 is IEEE binary64, 2 is a table wildcard.
    bits, kinds = [], []
    for value in values:
        kind = 2 if value is None else int(isinstance(value, float))
        kinds.append(kind)
        if kind == 1:
            value = struct.unpack("=q", struct.pack("=d", value))[0]
        bits.append(0 if kind == 2 else value)
    return torch.tensor(bits, dtype=torch.long), torch.tensor(kinds, dtype=torch.uint8)


def unpack_numbers(bits, kinds):
    values = []
    for word, kind in zip(bits.tolist(), kinds.tolist()):
        if kind == 2:
            word = None
        elif kind == 1:
            word = struct.unpack("=d", struct.pack("=q", word))[0]
        values.append(word)
    return values


def children(element):
    """Expand groups by substituting formal arguments while the XML roles are intact."""
    for child in element:
        if child.tag == "block":
            yield from children(child)
        elif child.tag == "group":
            template, *bindings = list(child)
            referenced = [int(i) for i in re.findall(r"%(\d+)", ET.tostring(template, encoding="unicode"))]
            for binding in bindings:
                args = binding.text.split()
                def replace(match):
                    key = match.group()[1:]
                    if key == "...":
                        return " ".join(args[max(referenced, default=-1) + 1:])
                    return args[int(key)]
                bound = deepcopy(template)
                for part in bound.iter():
                    if part.text:
                        part.text = re.sub(r"%\d+|%\.\.\.", replace, part.text)
                    for attr, value in part.attrib.items():
                        part.set(attr, re.sub(r"%\d+|%\.\.\.", replace, value))
                yield bound
        else:
            yield child


def affine(term, variables):
    """Return ordered (variable, integer coefficient) occurrences and an integer offset."""
    if isinstance(term, str):
        if term in variables:
            return [(term, 1)], 0
        return ([], int(term)) if re.fullmatch(r"[+-]?\d+", term) else None
    parts = [affine(child, variables) for child in term.children]
    if any(p is None for p in parts):
        return None
    if term.operator == "mul" and len(parts) == 2:
        left, right = parts
        if left[0] and right[0]:
            return None
        terms, constant = left if left[0] else right
        scale = right[1] if left[0] else left[1]
        return [(v, a * scale) for v, a in terms], constant * scale
    if term.operator not in ("add", "neg", "sub"):
        return None
    terms, offset = [], 0
    for i, (items, constant) in enumerate(parts):
        sign = -1 if term.operator == "neg" or (term.operator == "sub" and i) else 1
        terms.extend((name, sign * weight) for name, weight in items)
        offset += sign * constant
    return terms, offset


def store_literals(data, values):
    """Choose raw or dictionary storage using the actual word, tag and code widths."""
    words, kinds = pack_numbers(values)
    dictionary = {}
    codes = []
    for item in zip(words.tolist(), kinds.tolist()):
        codes.append(dictionary.setdefault(item, len(dictionary)))
    codes = integer_tensor(codes)
    word_size = words.element_size() + kinds.element_size()
    if len(dictionary) * word_size + codes.numel() * codes.element_size() < len(values) * word_size:
        keys = list(dictionary)
        words = torch.tensor([word for word, _ in keys], dtype=torch.long)
        kinds = torch.tensor([kind for _, kind in keys], dtype=torch.uint8)
        data.literal_ids = codes
    else:
        data.literal_ids = torch.empty(0, dtype=torch.int8)
    data.words, data.kinds = words, kinds
    data.literal_layout = torch.tensor([[len(words), len(values)]], dtype=torch.long)


def literal_cells(data):
    """Resolve local dictionary offsets in a batch containing raw and encoded graphs."""
    if not data.literal_ids.numel():
        return data.words, data.kinds
    stored, logical = data.literal_layout.unbind(1)
    starts = torch.repeat_interleave(logical.cumsum(0) - logical, logical)
    local_ids = torch.arange(starts.numel(), device=starts.device) - starts
    encoded = torch.repeat_interleave(stored < logical, logical)
    local_ids[encoded] = data.literal_ids.long()
    offsets = torch.repeat_interleave(stored.cumsum(0) - stored, logical)
    indices = offsets + local_ids
    return data.words[indices], data.kinds[indices]


class Builder:
    def __init__(self, expanded=False):
        self.expanded = expanded
        self.ops = []
        self.defaults = []
        self.edges = []
        self.names = {}
        self.payloads = {}
        self.domains = {}
        self.expressions = {}
        self.named_defaults = []
        self.symbols = {}

    def node(self, op):
        idx = len(self.ops)
        self.ops.append(OP[op])
        self.defaults.append(0)
        return idx

    def edge(self, src, dst, role="arg", slot=-1, weight=1, transform="identity"):
        self.edges.append((src, dst, ROLE.index(role), slot, weight, UNARY.index(transform)))

    def variable(self, name, kind, domain):
        node = self.node(kind)
        self.names[name] = node
        key = (kind, domain)
        if key not in self.domains:
            owner = self.node("domain")
            self.domains[key] = owner
            if all(lo == hi for lo, hi in domain):
                self.payloads[owner] = (1, [(lo,) for lo, _ in domain])
            else:
                self.payloads[owner] = (2, domain)
        self.edge(self.domains[key], node, "domain")

    def application_node(self, operator):
        if operator in intension_operators:
            return self.node(operator)
        return self.spelling_node(operator)

    def spelling_node(self, operator):
        owner = self.node("named_call")
        spelling = tuple(operator.encode("utf-8"))
        self.payloads[owner] = (len(spelling), [spelling])
        return owner

    def constant(self, literal):
        key = ("constant", type(literal), literal)
        if key not in self.expressions:
            owner = self.node("constant")
            self.payloads[owner] = (1, [(literal,)])
            self.expressions[key] = owner
        return self.expressions[key]

    def term(self, expr):
        if isinstance(expr, str):
            if expr in self.names:
                return self.names[expr]
            return self.constant(number(expr))
        # Shared expressions use the ordered input identities and transforms as their key.
        args = [self.argument(child) for child in expr.children]
        key = (expr.operator, tuple(args))
        if key not in self.expressions:
            owner = self.application_node(expr.operator)
            self.attach(owner, args, expr.operator not in ("add", "mul", "eq", "ne", "and", "or"))
            self.expressions[key] = owner
        return self.expressions[key]

    def argument(self, expr):
        if isinstance(expr, IntensionNode) and len(expr.children) == 1:
            if expr.operator in UNARY[1:]:
                return self.term(expr.children[0]), expr.operator
            if not self.expanded:
                return self.term(expr.children[0]), ("call", expr.operator)
        return self.term(expr), "identity"

    def attach(self, owner, args, ordered):
        uniform = bool(args) and all(op == args[0][1] for _, op in args)
        if uniform and isinstance(args[0][1], tuple):
            name = args[0][1][1]
            if name not in self.symbols:
                self.symbols[name] = self.spelling_node(name)
            self.named_defaults.append((self.symbols[name], owner))
        elif uniform:
            self.defaults[owner] = UNARY.index(args[0][1])
        for i, (node, op) in enumerate(args):
            if uniform:
                op = "identity"
            elif isinstance(op, tuple):
                key = ("unary_call", op[1], node)
                if key not in self.expressions:
                    call = self.application_node(op[1])
                    self.edge(node, call, slot=0)
                    self.expressions[key] = call
                node, op = self.expressions[key], "identity"
            self.edge(node, owner, slot=i if ordered else -1, transform=op)

    def row(self, op, terms, bound):
        owner = self.node("sum_" + op)
        for name, weight in terms:
            self.edge(self.names[name], owner, weight=weight)
        if isinstance(bound, str) and bound in self.names:
            self.edge(self.names[bound], owner, "rhs")
        else:
            self.payloads[owner] = (1, [(number(bound) if isinstance(bound, str) else bound,)])

    def predicate(self, root):
        if not isinstance(root, IntensionNode):
            raise ValueError("A predicate must be a named function application")
        if root.operator in COMPARISONS and len(root.children) == 2:
            if all(isinstance(t, str) and t in self.names for t in root.children):
                lhs, rhs = (self.names[t] for t in root.children)
                if self.expanded:
                    self.attach(self.node(root.operator), [(lhs, "identity"), (rhs, "identity")],
                                root.operator not in ("ne", "eq"))
                else:
                    self.edge(lhs, rhs, "binary_" + root.operator)
                return
            lhs, rhs = [affine(t, self.names) for t in root.children]
            if lhs is not None and rhs is not None:
                terms = lhs[0] + [(name, -w) for name, w in rhs[0]]
                self.row(root.operator, terms, rhs[1] - lhs[1])
                return
        owner = self.application_node(root.operator)
        self.attach(owner, [self.argument(t) for t in root.children],
                    root.operator not in ("ne", "eq", "or", "and", "add", "mul"))

    def constraint(self, c, variables):
        def scope(text):
            return parse_arg_variables(text, variables)
        def expr(text):
            return parse_intension_constraint("".join(text.split()), open_vocabulary=True)
        for attr in ("reifiedBy", "hreifiedFrom", "hreifiedTo", "type", "cost", "violationCost"):
            if attr in c.attrib:
                raise ValueError(f"Unsupported {attr} on {c.tag}")
        if c.tag == "sum":
            terms = scope(c.findtext("list"))
            weights = coefficients(c, len(terms))
            op, bound = c.findtext("condition").strip().strip("()").replace(" ", "").split(",")
            self.row(op, zip(terms, weights), bound)
        elif c.tag == "intension":
            self.predicate(expr(c.text))
        elif c.tag == "allDifferent":
            if any(p.tag != "list" for p in c) or len(c.findall("list")) > 1:
                raise ValueError("Compact allDifferent supports a single argument list")
            terms = scope(c.findtext("list", c.text))
            self.attach(self.node("allDifferent"), [self.argument(expr(t)) for t in terms], False)
        elif c.tag == "extension":
            names = scope(c.findtext("list"))
            relation = next(p for p in c if p.tag in ("supports", "conflicts"))
            owner = self.node(relation.tag)
            for i, name in enumerate(names):
                self.edge(self.names[name], owner, slot=i)
            text = (relation.text or "").strip()
            if "(" in text:
                rows = [tuple(None if s.strip() == "*" else number(s.strip()) for s in row.split(","))
                        for row in re.findall(r"\(([^()]*)\)", text)]
            else:
                rows = [(v,) for lo, hi in domain_ranges(text, "int") for v in range(lo, hi + 1)]
            if any(len(row) != len(names) for row in rows):
                raise ValueError("Table width differs from scope")
            self.payloads[owner] = len(names), rows
        elif c.tag == "element":
            owner = self.node("element")
            items = c.find("list")
            start = int(items.get("startIndex", "0"))
            for i, name in enumerate(scope(items.text), start):
                self.edge(self.term(name), owner, slot=i)
            for tag, role in (("index", "index"), ("value", "result")):
                part = c.find(tag)
                if part is None or part.get("rank", "any") != "any":
                    raise ValueError("Compact element requires an index of rank any and a value")
                self.edge(self.term(part.text.strip()), owner, role)
        else:
            raise ValueError(f"Unsupported compact constraint {c.tag}")

    def explicit_graph(self, label):
        """A controlled ablation with the same parsed operands and GINE vocabulary."""
        other = Builder()
        other.ops = self.ops.copy()
        other.defaults = [0] * len(other.ops)
        for src, dst, role, slot, weight, transform in self.edges:
            unary = transform or self.defaults[dst]
            if unary:
                node = other.node(UNARY[unary])
                other.edge(src, node)
                src = node
            if weight != 1:
                node = other.node("scale")
                other.payloads[node] = (1, [(weight,)])
                other.edge(src, node)
                src = node
            other.edge(src, dst, ROLE[role], slot)
        for owner, (width, rows) in self.payloads.items():
            if self.ops[owner] in (OP["supports"], OP["conflicts"]):
                for row in rows:
                    node = other.node("tuple")
                    other.edge(node, owner)
                    for i, value in enumerate(row):
                        cell = other.node("wildcard") if value is None else other.constant(value)
                        other.edge(cell, node, slot=i)
            else:
                other.payloads[owner] = (width, rows)
        return other.finish(label)

    def shared_relations(self):
        first, links = {}, {}
        for owner, (width, rows) in self.payloads.items():
            if self.ops[owner] not in (OP["supports"], OP["conflicts"]):
                continue
            # Table polarity and variable bindings belong to the consuming factor.
            key = width, tuple(tuple((type(v), v) for v in row) for row in rows)
            if key in first:
                links[owner] = (first[key], owner, ROLE.index("relation"), -1, 1, 0)
            else:
                first[key] = owner
        return links

    def domain_projections(self):
        """Reuse enumerated domains equal to a complete table column."""
        domain_of = {dst: src for src, dst, role, *_ in self.edges if role == ROLE.index("domain")}
        projected = {}
        for var, owner, role, slot, _, _ in self.edges:
            if self.ops[owner] not in (OP["supports"], OP["conflicts"]) or var not in domain_of:
                continue
            domain = domain_of[var]
            width, values = self.payloads[domain]
            if width != 1 or len(values) < 4 or domain in projected:
                continue
            # Compare both numeric type and value to preserve the symbolic data.
            entries = {(type(row[slot]), row[slot]) for row in self.payloads[owner][1]}
            if entries == {(type(v), v) for v, in values}:
                projected[domain] = (owner, domain, ROLE.index("projection"), slot, 1, 0)
        return projected

    def finish(self, label=None):
        if self.expanded:
            return self.explicit_graph(label)
        if not self.ops:
            # The empty conjunction is a satisfiable zero-variable instance.
            self.node("and")
        data = Data(num_nodes=len(self.ops))
        data.op = torch.tensor(self.ops, dtype=torch.uint8)
        data.named_default_index = torch.tensor(self.named_defaults, dtype=torch.long).reshape(-1, 2).T.contiguous()
        data.default_transform = torch.tensor(self.defaults, dtype=torch.uint8)
        projections = self.domain_projections()
        shared = self.shared_relations()
        incidences = self.edges + list(projections.values()) + list(shared.values())
        edges = torch.tensor(incidences, dtype=torch.long).reshape(-1, 6).T
        data.edge_index = edges[:2].to(torch.int32).contiguous()
        data.role = edges[2].to(torch.uint8)
        weights = edges[4].tolist()
        slots = edges[3].tolist()
        weighted = any(w != 1 for w in weights)
        ordered = any(s != -1 for s in slots)
        data.field_layout = torch.tensor([[len(incidences), weighted, ordered]], dtype=torch.int32)
        data.slot = integer_tensor(slots if ordered else [])
        data.weight = integer_tensor(weights if weighted else [])
        data.transform = edges[5].to(torch.uint8)
        packed = set(projections) | set(shared)
        owners, shapes, values = [], [], []
        for node, (width, rows) in self.payloads.items():
            if node in packed:
                continue
            owners.append(node)
            shapes.append((len(rows), width))
            values.extend(v for row in rows for v in row)
        data.payload_index = torch.tensor(owners, dtype=torch.long)
        data.shapes = torch.tensor(shapes, dtype=torch.int32).reshape(-1, 2)
        store_literals(data, values)
        if label is not None:
            data.y = torch.tensor([label], dtype=torch.float)
        return data


def coefficients(element, n):
    weights = []
    for token in element.findtext("coeffs", "").split():
        val, _, repeat = token.partition("x")
        weights.extend([int(val)] * (int(repeat) if repeat else 1))
    if weights and len(weights) != n:
        raise ValueError("Coefficient and term counts differ")
    return weights or [1] * n


def from_xcsp(path, deviation=None, expanded=False):
    root = ET.parse(path).getroot()
    variables = parse_all_variables(root.findall("variables"), domain_parser=domain_ranges)
    builder = Builder(expanded)
    for name, var in variables.integer_variables.items():
        builder.variable(name, var.variable_type, var.domain)
    for array in variables.array_variables.values():
        for name, var in array.variables.items():
            builder.variable(name, var.variable_type, var.domain)
    for constraint in children(root.find("constraints")):
        builder.constraint(constraint, variables)
    objectives = root.find("objectives")
    if objectives is None:
        return builder.finish()
    objective = next((e for e in objectives if e.tag in ("minimize", "maximize")), None)
    label = objectives.findtext("label")
    if objective is not None:
        if objective.get("type", "sum") != "sum" or sum(e.tag in ("minimize","maximize") for e in objectives) != 1:
            raise ValueError("Compact objectives support a single linear objective")
        owner = builder.node(objective.tag)
        names = parse_arg_variables(objective.findtext("list", objective.text), variables)
        for name, w in zip(names, coefficients(objective, len(names))):
            builder.edge(builder.names[name], owner, weight=w)
        if deviation is not None:
            optimum = exact_real(objectives.findtext("optimal"))
            if deviation <= 0 or optimum == 0:
                raise ValueError("Relative decision pairs require a positive deviation and nonzero optimum")
            margin = abs(optimum) * deviation * (1 if objective.tag == "minimize" else -1)
            graphs = []
            for target, feasible in ((optimum + margin, 1), (optimum - margin, 0)):
                builder.payloads[owner] = (1, [(target,)])
                graphs.append(builder.finish(feasible))
            return tuple(graphs)
    return builder.finish(int(label) if label is not None else None)


def from_terms(domains, predicates, objective=None, label=None, expanded=False):
    """Encode variable domains, predicate terms and an optional (sense, term) objective.

    Terms use named functional syntax. The caller supplies the interpretation of
    any external function symbols. Argument order and repeated occurrences are significant.
    """
    def parse(text):
        return parse_intension_constraint("".join(text.split()), open_vocabulary=True)

    builder = Builder(expanded)
    for name, (kind, domain) in domains.items():
        builder.variable(name, kind, domain_ranges(domain, kind))
    for predicate in predicates:
        builder.predicate(parse(predicate))
    if objective is not None:
        sense, term = objective
        if sense not in ("minimize", "maximize"):
            raise ValueError(f"Unknown objective sense {sense}")
        owner = builder.node(sense)
        builder.edge(builder.term(parse(term)), owner)
    return builder.finish(label)


def from_clauses(n_variables, clauses, label=None, expanded=False):
    builder = Builder(expanded)
    for i in range(1, n_variables + 1):
        builder.variable(i, "int", ((0, 1),))
    for clause in clauses:
        owner = builder.node("or")
        builder.attach(owner, [(builder.names[abs(v)], "not" if v < 0 else "identity") for v in clause], False)
    return builder.finish(label)


def from_dimacs(path, label=None, expanded=False):
    from .dimacs import read_dimacs
    nvars, clauses = read_dimacs(path)
    return from_clauses(nvars, clauses, label, expanded)



def upgrade_compact_graph(data):
    """Convert a graph saved by the triangular-table prototype before batching it."""
    if "matrix_size" not in data:
        return data
    if isinstance(data, Batch):
        return Batch.from_data_list([upgrade_compact_graph(g) for g in data.to_data_list()])
    device = data.op.device
    out = copy(data).cpu()
    owners = out.payload_index.tolist()
    shapes = out.shapes.tolist()
    values = unpack_numbers(out.words, out.kinds)
    triangle = iter(unpack_numbers(out.upper_words, out.upper_kinds))
    references = iter(out.matrix_index.tolist())
    for size in out.matrix_size.tolist():
        rows = [[] for _ in range(size)]
        for i in range(size):
            for j in range(i + 1, size):
                value = next(triangle)
                rows[i].extend((j, value))
                rows[j].extend((i, value))
        for row in rows:
            owners.append(next(references))
            shapes.append([size - 1, 2])
            values.extend(row)
    out.payload_index = torch.tensor(owners, dtype=torch.long)
    out.shapes = torch.tensor(shapes, dtype=torch.int32).reshape(-1, 2)
    out.named_default_index = torch.empty((2, 0), dtype=torch.long)
    store_literals(out, values)
    for key in ("upper_words", "upper_kinds", "matrix_index", "matrix_size"):
        del out[key]
    return out.to(device)


def decode_payloads(data):
    """Decode standalone or batched payloads, indexed by owner node."""
    data = upgrade_compact_graph(data)
    values = iter(unpack_numbers(*literal_cells(data)))
    decoded = {}
    for owner, (count, width) in zip(data.payload_index.tolist(), data.shapes.tolist()):
        decoded[owner] = [tuple(next(values) for _ in range(width)) for _ in range(count)]
    for base, use in data.edge_index[:, data.role == ROLE.index("relation")].T.tolist():
        decoded[use] = decoded[base]
    src, dst = data.edge_index[:, data.role == ROLE.index("projection")].tolist()
    _, slots = edge_fields(data)
    for table, domain, col in zip(src, dst, slots[data.role == ROLE.index("projection")].tolist()):
        decoded[domain] = [(v,) for v in sorted({row[col] for row in decoded[table]})]
    return decoded
