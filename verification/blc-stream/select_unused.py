"""Propose a single eager entry rewrite and its certificate. Untrusted: selective.py
has Lean decide every proposal."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

from lowering import Certificates


class Inapplicable(ValueError):
    """The eager entry has no supported unused initializer."""


def propose(raw, stage):
    terms = Certificates()
    root = terms.parse(raw)

    def children(node, expected):
        op, fields = terms.terms[node]
        if op != expected:
            raise Inapplicable("different strict entry or evaluation obligation")
        return fields

    def at(node, path):
        for op, index in path:
            node = children(node, op)[index]
        return node

    def rebuild(node, path, replacement):
        if not path:
            return replacement
        (op, i), *rest = path
        fields = list(children(node, op))
        fields[i] = rebuild(fields[i], rest, replacement)
        return terms.term(op, *fields)

    # Locate the entry at the input-to-source continuation, below its two binders.
    path = [('lam', 0), ('app', 1), ('lam', 0), ('app', 0), ('app', 0),
            ('lam', 0), ('lam', 0)]
    cont, value = children(at(root, path), 'app')
    binding, operand = children(children(cont, 'lam')[0], 'app')
    slots = 2
    if terms.terms[operand] != ('var', (0,)):
        # A fully applied identity function on a literal has two additional
        # operand slots. No arbitrary application receives this treatment.
        identity = terms.term('lam', terms.term('lam', terms.term(
            'app', terms.term('var', 0), terms.term('var', 1))))
        if value != identity:
            raise Inapplicable("no certified return for the initializer call")
        callee, ret = children(children(binding, 'lam')[0], 'app')
        if callee != terms.term('app', terms.term('var', 1), terms.term('var', 0)):
            raise Inapplicable("unknown evaluation context")
        value = operand
        binding, operand = children(children(ret, 'lam')[0], 'app')
        if children(operand, 'var') != (0,):
            raise Inapplicable("unrecognized return continuation")
        slots = 4
    guarded_body = children(binding, 'lam')[0]

    @lru_cache(None)
    def drop_unused(node, depth):
        op, fields = terms.terms[node]
        if op == 'var':
            i, = fields
            if depth <= i < depth + slots:
                raise Inapplicable("the body uses the binding or its operand slot")
            return terms.term(op, i if i < depth else i - slots)
        return terms.term(op, *(drop_unused(c, depth + (op == 'lam')) for c in fields))

    changed = rebuild(root, path, drop_unused(guarded_body, 0))
    if terms.terms[value][0] == 'lam':
        if slots != 2:
            raise Inapplicable("identity rule requires an octet")
        evidence = "closure"
    else:
        # Read the eight indicated bits. Lean independently checks every constructor
        # (including the pair combinator and terminator) against Code.byte.
        n = 0
        for _ in range(8):
            pair_bit, value = children(value, 'app')
            _, bit = children(pair_bit, 'app')
            index, = children(at(bit, [('lam', 0), ('lam', 0)]), 'var')
            if index not in (0, 1):
                raise Inapplicable("unrecognized bit constructor")
            n = 2 * n + (1 - index)
        evidence = {"identity_octet": n} if slots == 4 else n

    @lru_cache(None)
    def wire(node):
        op, fields = terms.terms[node]
        if op == 'var':
            return '1' * (fields[0] + 1) + '0'
        return ('00' if op == 'lam' else '01') + ''.join(wire(c) for c in fields)

    def pack(bits):
        padded = bits + '0' * (-len(bits) % 8)
        return bytes(int(padded[i:i+8], 2) for i in range(0, len(padded), 8))

    if raw != pack(wire(root)):
        raise Inapplicable("noncanonical eager artifact")
    return pack(wire(changed)), {"stage": stage, "evidence": evidence}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("identity", "mapper", "through"))
    for name in ("old", "candidate", "certificate"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        candidate, certificate = propose(args.old.read_bytes(), args.stage)
    except Inapplicable as error:
        parser.exit(1, f"{error}\n")
    args.candidate.write_bytes(candidate)
    args.certificate.write_text(json.dumps(certificate) + "\n")
