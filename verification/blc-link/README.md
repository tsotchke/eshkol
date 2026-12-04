# Linking two closed BLC terms and framing their packed bytes

For closed terms P and Q, define `link P Q` as `λ. Q (P 0)`. Lean 4.35.0 proves that the link is closed, that applying it to any argument x takes one normal-order step to `Q (P x)`, and that its wire form is exactly eight bits longer than the two components together. It also proves that a packed term followed by any further octets decodes to that term and leaves every following octet available. [Link.lean](Link.lean)

The development reuses the `blc-memo` model unchanged. `Lazy` supplies terms, substitution, `step` and the fuel-indexed `reference` evaluator. `Syntax` supplies `wire`, `parse` and `parse_prefix`. Nothing is redefined here. [Lazy](../blc-memo/Lazy.lean) · [Syntax](../blc-memo/Syntax.lean)

## Replay

From the repository root, with Python 3 and Lean 4.35.0 on PATH (or pass `--lean` with the binary path):

```sh
python3 verification/blc-link/replay.py
```

The driver builds the nine `blc-memo` modules that `Syntax` depends on, then `Link`, `Controls` and `Rows`, in a fresh temporary directory. It compares the axiom report of each public theorem with the pinned list below and requires Lean to refuse four altered controls. It then regenerates the codec rows and requires them to equal the committed file. It needs only Lean's `Init` library and no Eshkol executable.

## What Lean proves

| Theorem | Statement |
|---|---|
| `closedLink` | If P and Q are closed, `link P Q` is closed. |
| `composition` | For closed P and Q and any x, `step (app (link P Q) x) = some (app Q (app P x))`. The argument may be open and either component may diverge. |
| `compositionResult` | `(link P Q) x` and `Q (P x)` reach the same results under `reference` at some finite fuel. |
| `linkBits` | `(wire (link P Q)).length = (wire P).length + (wire Q).length + 8`, for all terms. |
| `framing` | `readFrame` on `wire t`, then padding to the octet boundary, then any input, returns `t` and that input. The padding bits are arbitrary. |
| `byteFraming` | The same result on octets: `readFrame (unpackBytes (encodeBytes t ++ input)) = some (t, unpackBytes input)`. |
| `unpack_encode`, `aligned` | Packing emits whole octets, most significant bit first, and unpacking recovers the padded bit string. |
| `standalone`, `packedRoundTrip` | `artifact` accepts a closed term with its final-octet padding and nothing else. |
| `rejectTrailing` | `artifact` refuses any bit after the frame. |
| `linkBytes_correct` | For closed P and Q, `linkBytes (encodeBytes P) (encodeBytes Q) = some (encodeBytes (link P Q))`. |

The eight bits are one abstraction (`00`), two applications (`01` twice) and one reference to the new binder (`10`). The size law counts term bits. Each packed file also carries up to seven padding bits, so file sizes in octets need not add.

`readFrame` skips only the remaining bits of the term's final octet. `artifact` is the stricter reader used for linking: one frame, no trailing input, closed term.

## Controls

[Controls.lean](Controls.lean) evaluates concrete cases in the kernel against octets written out by hand. The identity `λ.0` packs to `20` and `λλ.1` to `0C`. Linking them gives `10 C9 40` in one order and `12 43 40` in the other. The file also checks arbitrary final-octet padding, a refused trailing octet, a refused open term, a truncated term and empty input.

The replay then changes one control at a time and requires Lean to report the altered proposition false: a different octet in the linked artifact, acceptance of a trailing octet, acceptance of an open term, and a link costing seven bits.

## Rows for the Eshkol implementation

[Rows.lean](Rows.lean) evaluates `encodeBytes`, `readFrame`, `artifact` and `linkBytes` on a fixed corpus and prints 2,816 rows: 256 terms to pack, 2,304 octet strings to read and 256 pairs to link. The inputs include every single octet, 1,024 two-octet strings, each packed term alone, with following octets, with its padding bits set and with its last octet removed. The replay requires the committed [link-rows.txt](../../tests/fixtures/blc/link-rows.txt) to be exactly this output.

`core.blc_link` is checked against that file on JIT and AOT, without Lean:

```sh
BUILD_DIR=build bash scripts/run_blc_link_gate.sh
```

A row carries bit strings and octets only. Both are the same for a zero-based term here and its one-based form in `core.blc`, so the index convention does not cross this boundary. [Module reference](../../docs/reference/stdlib/blc_link.md)

## Axioms

| Theorems | Axioms reported by `#print axioms` |
|---|---|
| `closedLink`, `composition`, `compositionResult`, `linkBits`, `framing`, `aligned`, `packedRoundTrip`, `standalone`, `rejectTrailing` | `propext`, `Quot.sound` |
| `unpack_encode`, `byteFraming`, `linkBytes_correct` | `propext`, `Classical.choice`, `Quot.sound` |

The replay fails when any theorem's report differs from this table.

## Scope

**Index convention.** Every statement concerns `Verificatum.Lazy.Term`, whose variables are zero-based: `var 0` refers to the innermost binder and has wire form `10`. `core.blc` represents the same term as `(var 1)`. `Syntax.lean` relates the two representations through `present` and `readTerm`. These proofs stay on the zero-based side.

**Executable codec.** `encodeBytes`, `unpackBytes`, `artifact` and `linkBytes` are Lean definitions. `core.blc_link` implements the same operations in Eshkol and agrees with them on the 2,816 rows. That is agreement on a finite corpus. The theorems above are not proved of the Eshkol code, and the decoder it calls is `core.blc`'s `blc-decode`, whose agreement with `parse` rests on the same rows and on the `blc-memo` syntax replay.

**Evaluation.** `composition` is a statement about one `step` of the normal-order reducer and `compositionResult` about `reference`. Cost under the sharing machine, the memoizing evaluator and the bounded byte observer are outside the claim.
