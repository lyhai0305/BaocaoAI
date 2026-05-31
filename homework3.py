import os
from collections import deque
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Set, Tuple, FrozenSet


@dataclass(frozen=True, order=True)
class Literal:
    neg: bool
    pred: str
    args: Tuple[str, ...]

    def negate(self) -> "Literal":
        return Literal(not self.neg, self.pred, self.args)

    def __str__(self) -> str:
        sign = "~" if self.neg else ""
        return f"{sign}{self.pred}({','.join(self.args)})"


Clause = FrozenSet[Literal]
Substitution = Dict[str, str]

# Practical safety limits. They prevent infinite derivations on cyclic KBs.
MAX_STEPS = 20000
MAX_CLAUSES = 120000
MAX_CLAUSE_LEN = 80


def is_var(term: str) -> bool:
    # In the assignment, variables start with a lowercase letter.
    return bool(term) and term[0].islower()


def parse_literal(text: str) -> Literal:
    text = "".join(text.split())
    neg = text.startswith("~")
    if neg:
        text = text[1:]
    left = text.index("(")
    right = text.rindex(")")
    pred = text[:left]
    args = tuple(arg for arg in text[left + 1:right].split(",") if arg != "")
    return Literal(neg, pred, args)


def canonicalize_clause(clause: Iterable[Literal]) -> Clause:
    """Rename variables inside one clause to v0, v1, ... for duplicate detection."""
    var_map: Dict[str, str] = {}
    next_id = 0
    new_lits: List[Literal] = []

    for lit in sorted(clause, key=str):
        new_args = []
        for arg in lit.args:
            if is_var(arg):
                if arg not in var_map:
                    var_map[arg] = f"v{next_id}"
                    next_id += 1
                new_args.append(var_map[arg])
            else:
                new_args.append(arg)
        new_lits.append(Literal(lit.neg, lit.pred, tuple(new_args)))

    return frozenset(new_lits)


def standardize_clause(clause: Clause, suffix: int) -> Clause:
    """Give variables fresh names before resolving two clauses."""
    var_map: Dict[str, str] = {}
    fresh_lits: List[Literal] = []

    for lit in clause:
        args = []
        for arg in lit.args:
            if is_var(arg):
                if arg not in var_map:
                    var_map[arg] = f"{arg}_{suffix}_{len(var_map)}"
                args.append(var_map[arg])
            else:
                args.append(arg)
        fresh_lits.append(Literal(lit.neg, lit.pred, tuple(args)))

    return frozenset(fresh_lits)


def parse_sentence(line: str, sentence_id: int) -> Clause:
    line = "".join(line.split())
    if "=>" in line:
        left, right = line.split("=>")
        premises = [parse_literal(part) for part in left.split("&")]
        conclusion = parse_literal(right)
        literals = [premise.negate() for premise in premises]
        literals.append(conclusion)
    else:
        literals = [parse_literal(line)]

    # Standardize variables in each input sentence apart from other sentences.
    return canonicalize_clause(standardize_clause(frozenset(literals), sentence_id))


def deref(term: str, subst: Substitution) -> str:
    seen = set()
    while is_var(term) and term in subst and subst[term] != term and term not in seen:
        seen.add(term)
        term = subst[term]
    return term


def unify_term(a: str, b: str, subst: Substitution) -> Optional[Substitution]:
    a = deref(a, subst)
    b = deref(b, subst)

    if a == b:
        return subst
    if is_var(a):
        subst[a] = b
        return subst
    if is_var(b):
        subst[b] = a
        return subst
    return None


def unify_args(args1: Tuple[str, ...], args2: Tuple[str, ...]) -> Optional[Substitution]:
    if len(args1) != len(args2):
        return None
    subst: Substitution = {}
    for a, b in zip(args1, args2):
        subst = unify_term(a, b, subst)
        if subst is None:
            return None
    return subst


def apply_subst_term(term: str, subst: Substitution) -> str:
    result = deref(term, subst)
    return result


def apply_subst_literal(lit: Literal, subst: Substitution) -> Literal:
    return Literal(lit.neg, lit.pred, tuple(apply_subst_term(arg, subst) for arg in lit.args))


def has_exact_tautology(clause: Clause) -> bool:
    seen = set()
    for lit in clause:
        opposite = Literal(not lit.neg, lit.pred, lit.args)
        if opposite in seen:
            return True
        seen.add(lit)
    return False


def factor_clause_once(clause: Clause) -> Set[Clause]:
    """Return one-step factors of a clause, plus the original clause."""
    results = {canonicalize_clause(clause)}
    lits = list(clause)
    for i in range(len(lits)):
        for j in range(i + 1, len(lits)):
            a, b = lits[i], lits[j]
            if a.neg == b.neg and a.pred == b.pred and len(a.args) == len(b.args):
                subst = unify_args(a.args, b.args)
                if subst is None:
                    continue
                factored = [apply_subst_literal(l, subst) for l in lits]
                can = canonicalize_clause(factored)
                if not has_exact_tautology(can):
                    results.add(can)
    return results


def all_factors(clause: Clause) -> Set[Clause]:
    """Compute a small factoring closure used after each resolution step."""
    seen = {canonicalize_clause(clause)}
    queue = deque(seen)
    while queue:
        current = queue.popleft()
        for nxt in factor_clause_once(current):
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
                if len(seen) > 50:  # avoid spending too much time only on factoring
                    return seen
    return seen


def resolvents(c1: Clause, c2: Clause, fresh_id: int) -> Set[Clause]:
    # Standardize both clauses apart for this resolution attempt.
    sc1 = standardize_clause(c1, fresh_id * 2)
    sc2 = standardize_clause(c2, fresh_id * 2 + 1)
    output: Set[Clause] = set()

    for l1 in sc1:
        for l2 in sc2:
            if l1.pred != l2.pred or l1.neg == l2.neg or len(l1.args) != len(l2.args):
                continue
            subst = unify_args(l1.args, l2.args)
            if subst is None:
                continue

            new_lits = []
            for lit in sc1:
                if lit != l1:
                    new_lits.append(apply_subst_literal(lit, subst))
            for lit in sc2:
                if lit != l2:
                    new_lits.append(apply_subst_literal(lit, subst))

            if not new_lits:
                output.add(frozenset())
                continue

            base = canonicalize_clause(new_lits)
            if len(base) <= MAX_CLAUSE_LEN and not has_exact_tautology(base):
                output.update(all_factors(base))

    return output


def negate_query_clause(query: str) -> Clause:
    return frozenset([parse_literal(query).negate()])


def prove(query: str, kb_clauses: List[Clause]) -> bool:
    """Set-of-support resolution. Return True iff KB entails query."""
    start = canonicalize_clause(negate_query_clause(query))
    all_clauses: Set[Clause] = set(kb_clauses)
    all_clauses.add(start)

    sos = deque([start])
    processed: Set[Clause] = set()
    steps = 0
    fresh_id = 1

    while sos and steps < MAX_STEPS and len(all_clauses) < MAX_CLAUSES:
        current = sos.popleft()
        if current in processed:
            continue
        processed.add(current)

        # Snapshot: newly generated clauses are processed in later iterations.
        partners = list(all_clauses)
        for other in partners:
            if steps >= MAX_STEPS or len(all_clauses) >= MAX_CLAUSES:
                break
            steps += 1
            fresh_id += 1
            for res in resolvents(current, other, fresh_id):
                if len(res) == 0:
                    return True
                if res not in all_clauses:
                    all_clauses.add(res)
                    sos.append(res)

    return False


def read_input(path: str = "input.txt") -> Tuple[List[str], List[Clause]]:
    with open(path, "r", newline="") as f:
        raw_lines = [line.strip() for line in f.readlines() if line.strip() != ""]

    idx = 0
    n = int(raw_lines[idx])
    idx += 1
    queries = raw_lines[idx:idx + n]
    idx += n
    k = int(raw_lines[idx])
    idx += 1

    kb = []
    for sid in range(k):
        kb.append(parse_sentence(raw_lines[idx + sid], sid + 1))
    return queries, kb


def write_output(answers: List[bool], path: str = "output.txt") -> None:
    with open(path, "w", newline="\n") as f:
        f.write("\n".join("TRUE" if ans else "FALSE" for ans in answers))
        f.write("\n")


def main() -> None:
    queries, kb = read_input("input.txt")
    answers = [prove(query, kb) for query in queries]
    write_output(answers, "output.txt")


if __name__ == "__main__":
    main()
