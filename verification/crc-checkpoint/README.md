# How much CRC-32 history must survive a checkpoint

A stream is checksummed with IEEE CRC-32. Part way through, the computation is handed to a receiver that has not seen the prefix. At most `B` further octets may follow, the client may stop after any number of them, and the only output is the low bit of the checksum at EOF. This directory answers how many bits about the prefix the receiver needs, and runs a receiver that uses exactly that many.

For `B = 7` the answer is eight bits. Two four-byte histories with different checksums share that checkpoint and cannot be told apart by any admitted suffix; one more permitted octet separates them.

## Replay

```sh
python3 verification/crc-checkpoint/replay.py
BUILD_DIR=build bash scripts/run_crc_checkpoint_gate.sh
```

Use Lean 4.35.0 on `PATH`, or pass `--lean /path/to/lean`. The proof imports only `Init`. The gate needs a built `eshkol-run`.

## The result

[Observability.lean](Observability.lean) works with any finite binary state on which every input octet acts by one linear map plus an octet-dependent offset, observed at EOF by a linear functional plus a constant.

| Statement | Theorem |
|---|---|
| Running one suffix from two states cancels every offset: the outputs differ by the functional of the linear map applied to the state difference | `run_difference`, `output_difference` |
| Two states agree on every suffix of length at most `B` exactly when their difference lies in the kernel of the first `B + 1` observability rows | `equivalent_iff_kernel` |
| Equivalently, exactly when they agree on the `B + 1` answers to zero suffixes, the checkpoint | `equivalent_iff_checkpoint` |
| The checkpoint after one more octet is the old checkpoint shifted down and corrected by a term that depends only on the octet and the position | `advance_checkpoint`, `eof_checkpoint` |
| A decoder from image coordinates reproduces every admitted observation | `reconstruct` |
| If the checkpoint image has `2^r` reachable points, a fixed-width encoding of `w` bits that is always correct has `w ≥ r` | `fixed_width_minimum` |

For CRC-32 itself, with the reflected polynomial `0xEDB88320`:

| Statement | Theorem |
|---|---|
| The bit recurrence is linear and the octet step is the usual one | `ticks_linear`, `byte_recurrence` |
| Histories `00 00 00 00` and `6e 2b ac d8` agree on every suffix of length at most seven | `same_at_seven` |
| They disagree after eight zero octets | `separated_at_eight` |
| 32 four-byte histories each change exactly one register bit, and 32 each change exactly one future answer | `register_units`, `future_units` |
| The state after a four-byte history is affine in the history word, and so is each zero-suffix answer | `reach_xor`, `shift_xor` |
| Certificate history `i` changes answer `k` exactly when `k = i`; every pattern of the first 32 answers is realized by a four-byte history | `future_unit`, `select_shift`, `realized` |
| **An always-correct fixed-width checkpoint of `w` bits exists exactly when `min(B + 1, 32) ≤ w`** | `checkpoint_width`, with `width_lower` and `width_attained`; restated as `Widening.width_exact` |
| Widening the allowance from `B` to `B'` needs exactly `min(B'+1, 32) − min(B+1, 32)` further bits in every fiber | `project_join`, `discarded_join`, `join_project`, `fiber_minimum` |

`checkpoint_width` is the width result for CRC-32 as one theorem, for every allowance `B` and every width `w`. An encoder is any function from histories to `w`-bit values; it is sound if histories it merges agree on every admitted suffix.

The lower bound uses the rank certificate `future_units` and affinity. The 32 certificate histories each change one answer, so selecting them by the bits of a 32-bit pattern gives a four-byte history with that pattern of answers. That yields `2 ^ min(B+1, 32)` reachable histories no sound encoder may merge. The upper bound packs the `B + 1` answers when `B + 1 ≤ 32` and sends the register otherwise. The theorem does not use `register_units`: each certificate history is itself a reachable witness. `register_units` and `fixed_width_minimum` remain as the general statement for a system given image coordinates and reachability.

## A receiver that uses eight bits

[residual.esk](residual.esk) is the receiver for `B = 7`. Its first input octet is the checkpoint. Each further octet consumes one prediction and corrects the rest with seven fixed masks. At EOF it emits one octet, 0 or 1. [residual.blc8](residual.blc8) is its 461-byte BLC8 form, produced by an external compiler; this directory holds the bytes and pins their digest.

The source is written for that compiler's lowering, in which a conditional applies a Church boolean. It is included for reference and is not run natively.

The gate runs the packed receiver with `blc-run-bytes` from `core.blc_bytes`, on JIT and AOT with identical output. [Rows.lean](Rows.lean) evaluates the Lean model on five histories, every allowance from zero to seven, every stop length, and zero, all-ones, counting and single-bit suffixes: 1,545 rows, committed as `tests/fixtures/blc/crc-rows.txt`. Each row gives the checkpoint octet, the suffix and the expected low bit. The receiver is given only the checkpoint and the suffix.

The replay requires three agreements before the gate is meaningful:

- the committed rows are exactly what the Lean model prints;
- Python's `zlib.crc32` gives the same checkpoint and the same answer on every row;
- the term the gate decodes is exactly the term in `residual.blc8`.

## Controls

Lean must refuse six false statements, and accept the true counterpart of each: the two histories equal at allowance eight, the two histories separated within allowance seven, a seven-bit checkpoint at allowance seven, a checkpoint wider than the register, a sound seven-bit encoder at allowance seven (eight bits is accepted), and a sound 31-bit encoder at allowance forty (32 bits is accepted). The last two are requested from `checkpoint_width` itself.

## Axioms

Nine of the 28 pinned theorems use `propext`, `Quot.sound` and `Classical.choice`: `fixed_width_minimum`, `fiber_minimum`, `reach_xor`, `shift_xor`, `select_shift`, `realized`, `width_lower`, `checkpoint_width` and `width_exact`. The remaining 19 use `propext` and `Quot.sound`. `Classical.choice` enters through the bit-vector simplification lemmas, not through a choice of encoder: `width_attained` constructs its encoder and does not use it. The concrete CRC statements are checked by kernel `decide`; `native_decide` is not used.

## Scope

**Model.** The theorems are about the transition model in `Observability.lean`. Agreement with a real CRC-32 implementation is by comparison with `zlib` on the row corpus.

**Receiver.** `checkpoint_width` is about encoders and the model. It says an eight-bit checkpoint suffices at allowance seven; it does not say that `residual.blc8` is a correct receiver for one. No theorem relates the packed receiver to the model. The gate establishes conformance on 1,545 generated rows for allowance at most seven, which is evidence about those rows and not a proof of the receiver.

**Contract.** The bound is for this observation: one low bit at EOF, any stop length up to `B`, zero error, fixed width, no other information about the history. A contract that requires the whole checksum, or EOF at exactly `B`, observes a different function.

**Authority.** Whether a suffix is admitted against the allowance is the caller's check and is not modelled here. Nothing is claimed about an untrusted transport, about migrating a running computation, or about cost.
