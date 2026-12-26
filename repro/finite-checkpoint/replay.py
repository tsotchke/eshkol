"""Learn the H/S accumulator, build minimal checkpoint layers and test the Eshkol reader."""
import argparse
from itertools import product
from pathlib import Path
import subprocess
import tempfile

from group_history import I, action, identify

ROOT = Path(__file__).resolve().parent


def checkpoint_layers(table):
    # State 0 is the empty word in the learned table.
    projections, layers = [], []
    for horizon in range(len(table) + 1):
        ids, rows, projection = {}, [], []
        for state, moves in enumerate(table):
            next_classes = tuple(projections[-1][moves[a]] for a in "hs") if horizon else (-1, -1)
            row = (int(state == 0), *next_classes)
            if row not in ids:
                ids[row] = len(rows)
                rows.append(row)
            projection.append(ids[row])
        layers.append(rows)
        projections.append(projection)
        if horizon and projection == projections[-2]:
            return projections, layers
    raise AssertionError("finite refinement did not stabilize")


def vector(seq):
    if isinstance(seq, int):
        return str(seq)
    return "(vector " + " ".join(map(vector, seq)) + ")"


def verify(compiler=None):
    reps, table, queries = identify(lambda w: action(w) == I)
    frames = list(map(action, reps))
    assert len(set(frames)) == len(reps) == 24
    for i, prefix in enumerate(reps):
        for gate in "hs":
            assert frames[table[i][gate]] == action(prefix + gate)
    projections, layers = checkpoint_layers(table)
    counts = [len(layer) for layer in layers]
    assert counts == [2, 4, 7, 12, 17, 22, 24, 24]
    inverse_lengths = []
    suffixes = [""]
    for depth in range(1, len(layers)):
        suffixes.extend(map("".join, product("hs", repeat=depth)))
    for prefix in reps:
        inverse_lengths.append(min(len(s) for s in suffixes if action(prefix+s) == I))
    # Compare predictions on all 24 states and all legal suffixes directly.
    for k, projection in enumerate(projections):
        observations = []
        for i, prefix in enumerate(reps):
            answers = []
            for suffix in suffixes:
                if len(suffix) > k:
                    break
                label = projection[i]
                for step, gate in enumerate(suffix):
                    label = layers[k-step][label][1 + "hs".index(gate)]
                accepted = layers[k-len(suffix)][label][0]
                assert accepted == (action(prefix + suffix) == I)
                answers.append(accepted)
            observations.append(tuple(answers))
        assert len(set(observations)) == counts[k]
        assert counts[k] == sum(d <= k for d in inverse_lengths) + int(max(inverse_lengths)>k)
    if compiler:
        # Publish each projection, answer, and legal transition through the actual API.
        moves = [[row[g] for g in "hs"] for row in table]
        code = "(require checkpoint)\n"
        code += "(define machine (checkpoint-build " + vector([1]+[0]*23) + " " + vector(moves) + " 50))\n"
        code += """(define projections (vector-ref machine 0))
(define layers (vector-ref machine 1))
(define (emit n) (display n) (newline))
(do ((k 0 (+ k 1))) ((= k (vector-length layers)))
  (do ((i 0 (+ i 1))) ((= i 24))
    (let ((c (checkpoint-label projections k i)))
      (emit c) (emit (checkpoint-answer layers k c))
      (if (> k 0) (begin (emit (checkpoint-advance layers k c 0))
                          (emit (checkpoint-advance layers k c 1))) 0))))
"""
        expected = []
        for k, proj in enumerate(projections):
            for c in proj:
                expected.extend([c, layers[k][c][0]])
                if k:
                    expected.extend(layers[k][c][1:])
        # A non-group machine with three gates, three observations and an absorbing state.
        obs = [7, 7, 9, 7, 11]
        moves = [[1, 2, 0], [3, 2, 1], [4, 2, 2], [4, 4, 4], [4, 4, 4]]
        code += "(define m (checkpoint-build " + vector(obs) + " " + vector(moves) + " 50))\n"
        code += """(define (follow state word horizon)
  (if (= horizon 0) (checkpoint-answer (vector-ref m 1) 0 state)
      (let ((next (checkpoint-advance (vector-ref m 1) (checkpoint-level m horizon)
                                      state (remainder word 3))))
        (follow next (quotient word 3) (- horizon 1)))))
(do ((k 0 (+ k 1))) ((= k 6))
  (do ((i 0 (+ i 1))) ((= i 5))
    (do ((w 0 (+ w 1))) ((= w (expt 3 k)))
      (emit (follow (checkpoint-label (vector-ref m 0) (checkpoint-level m k) i) w k)))))
(define empty-menu (checkpoint-build (vector 42) (vector (vector)) 2))
(emit (checkpoint-answer (vector-ref empty-menu 1) (checkpoint-level empty-menu 90) 0))
"""
        for k in range(6):
            for i in range(len(obs)):
                for w in range(3**k):
                    state = i
                    for _ in range(k):
                        state = moves[state][w%3]
                        w //= 3
                    expected.append(obs[state])
        expected.append(42)
        code += """(define (suffix-code xs acc)
  (if (null? xs) acc (suffix-code (cdr xs) (+ (* 2 acc) (car xs)))))
(do ((i 0 (+ i 1))) ((= i 24))
  (do ((j 0 (+ j 1))) ((= j 24))
    (let ((w (checkpoint-separator machine 100 i j)))
      (emit (if w (suffix-code w 1) 0)))))
"""
        for left in reps:
            for right in reps:
                w = next((s for s in suffixes if (action(left+s)==I) != (action(right+s)==I)), None)
                expected.append(0 if w is None else int("1"+w.translate(str.maketrans("hs","01")),2))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "consumer.esk"
            path.write_text(code)
            binary = Path(temp) / "consumer"
            subprocess.run([compiler, "-I", str(ROOT), "-O2", "-o", str(binary), str(path)],
                           check=True, timeout=300, stdout=subprocess.DEVNULL)
            output = subprocess.check_output([binary], text=True, timeout=180)
            jit = subprocess.check_output([compiler, "-I", str(ROOT), "-r", str(path)],
                                          text=True, timeout=300)
            assert jit == output, "JIT and AOT outputs differ"
            assert list(map(int, output.split())) == expected
            path.write_text("""(require checkpoint)
(define mode (string->number (read-line (current-input-port))))
(define m (checkpoint-build (vector 0 1) (vector (vector 1) (vector 1)) 0))
(cond ((= mode 0) (display (checkpoint-level m 1)))
      ((= mode 1) (display (checkpoint-advance (vector-ref m 1) 0 0 0)))
      ((= mode 2) (display (checkpoint-build (vector 0) (vector (vector 1)) 1)))
      (else (display (checkpoint-build (vector 0 1) (vector (vector) (vector 0)) 1))))
""")
            subprocess.run([compiler, "-I", str(ROOT), "-O2", "-o", str(binary), str(path)],
                           check=True, timeout=300, stdout=subprocess.DEVNULL)
            for mode in range(4):
                outcome = subprocess.run([binary],text=True,input=f"{mode}\n",capture_output=True, timeout=30)
                assert outcome.returncode and ("checkpoint" in outcome.stderr or
                                               "continuation" in outcome.stderr), outcome
    return counts, queries, inverse_lengths


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--compiler", help="path to eshkol-run")
    args = cli.parse_args()
    if not __debug__:
        cli.error("run with assertions enabled")
    counts, queries, lengths = verify(args.compiler)
    print("JIT + AOT and four AOT refusal cases passed" if args.compiler else "Oracle only")
    print("Checkpoint classes:", counts, "queries:", queries,
          "inverse distance histogram:", [lengths.count(i) for i in range(max(lengths)+1)])
