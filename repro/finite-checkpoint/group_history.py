"""Finite projective action, positive witnesses, and Boolean-query state identification."""
from collections import deque
from functools import lru_cache

# +X, -X, +Y, -Y, +Z, -Z. Permutations act in chronological order.
I = tuple(range(6))
H = (4, 5, 3, 2, 0, 1)
S = (2, 3, 1, 0, 4, 5)


def compose(a, b):
    return tuple(b[i] for i in a)


def action(word):
    result = I
    for letter in word:
        result = compose(result, {"h": H, "s": S}[letter])
    return result


def identify(returns_identity):
    """Learn a group automaton using only membership in the identity language.
    An accepting suffix uniquely identifies a state by right cancellation.
    """
    @lru_cache(None)
    def ask(word):
        return returns_identity(word)

    names = [""]
    suffixes = [""]
    transitions = []
    for prefix in names:
        row = {}
        for letter in "hs":
            word = prefix + letter
            found = next((i for i, tail in enumerate(suffixes) if ask(word+tail)), None)
            if found is None:
                queue = deque([""])
                while True:
                    tail = queue.popleft()
                    if ask(word+tail):
                        break
                    queue.extend(tail+c for c in "hs")
                found = len(names)
                names.append(word)
                suffixes.append(tail)
            row[letter] = found
        transitions.append(row)
    return names, transitions, ask.cache_info().misses
