"""Read the declared variables and zero-terminated clauses of a DIMACS CNF."""


def read_dimacs(path):
    header = None
    clauses = []
    current = []
    with open(path) as stream:
        for line_number, line in enumerate(stream, 1):
            words = line.split()
            if not words or words[0] == "c":
                continue
            if words[0] == "p":
                if header is not None or len(words) != 4 or words[1] != "cnf":
                    raise ValueError(f"Invalid DIMACS header at line {line_number}")
                header = tuple(map(int, words[2:]))
                if min(header) < 0:
                    raise ValueError("Negative DIMACS count")
                continue
            if header is None:
                raise ValueError("DIMACS clause precedes header")
            for literal in map(int, words):
                if abs(literal) > header[0]:
                    raise ValueError(f"Undeclared DIMACS variable at line {line_number}")
                if literal:
                    current.append(literal)
                else:
                    clauses.append(current)
                    current = []
    if header is None or current or len(clauses) != header[1]:
        raise ValueError("Missing DIMACS header, terminator or declared clause")
    return header[0], clauses
