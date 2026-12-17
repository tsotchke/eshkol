# Do the packed BLC8 stream filters compute their source streams on every finite input?

P maps carriage return to line feed over a byte stream. Q emits its input through the first line feed, inclusive. Each is a closed BLC term packed into octets: P is 1,225 bits in 154 bytes and Q is 1,000 bits in 125 bytes. Lean 4.35.0 proves `StreamCore.StreamCorrect` for P, for Q and for Q after P. For every finite input cut, every output position and every proposed answer, the source stream gives that byte or completion exactly when the `blc-memo` closure normalizer returns its encoding at some finite fuel. A cut may end with the writer still open or at EOF. [Normalizer.lean](Normalizer.lean)

The proofs reuse the existing model unchanged. `Lazy` supplies terms, the closure machine `run` and the reference reducer. `Syntax` supplies the wire codec. `Link` supplies `link`, `artifact`, `encodeBytes` and `linkBytes`. [blc-memo](../blc-memo/README.md) · [blc-link](../blc-link/README.md)

## Replay

From the repository root, with Python 3 and Lean 4.35.0 on PATH (or pass `--lean` with the binary path):

```sh
python3 verification/blc-stream/replay.py
```

The driver checks the five packed files against pinned SHA-256 digests. It builds the `blc-memo` modules, `Link` and the seven modules here in a fresh temporary directory. It then generates `Artifacts.lean`, which states every claim about the packed files, and has the kernel check it. It reads the named module sources, builds `Resolution` and checks the module-to-file statements (47 pinned axiom reports and six false statements). It then checks the eager lowering described below: 11 more packed files, 38 more pinned axiom reports and five more false statements. Last it checks the higher-order realizers: seven more packed files, 36 more pinned axiom reports and five more false statements. It needs only Lean's `Init` library and no Eshkol executable.

The native gate described below is separate and needs a built `eshkol-run`.

## From source to the packed files

| Obligation | Evidence |
|---|---|
| Source streaming law | For any composition of total byte maps and inclusive prefix predicates, one pull loop preserves emitted bytes and completion on every finite cut. `streaming_correct` in [Stream.lean](Stream.lean) |
| Binding and closure | Every admitted resolved core expression lowers to an in-scope term, and a closed entry stays closed inside the byte-stream adapters. `lowerScoped`, `compileClosed` in [Core.lean](Core.lean) |
| The actual bytes | `sourceP` and `sourceQ` are resolved models of the two filters, written by hand in the core language. Kernel reduction identifies `encodeBytes` of their lowerings with `p.blc8` and `q.blc8`, and `linkBytes` of those files with `pq.blc8` and `qp.blc8`. `pBytes`, `qBytes`, `pqArtifact`, `qpArtifact` in the generated module |
| Compiled execution | A weak-head relation follows the live closure across each interaction. A separate adequacy proof reaches the fuel-indexed machine. [Residual.lean](Residual.lean) · [Filters.lean](Filters.lean) · [Normalizer.lean](Normalizer.lean) |

The packed files are inputs to the proof. They were produced by a source-to-BLC8 compiler that is outside this repository. The proof does not trust that compiler: the kernel recomputes the bytes from the resolved models.

## From named modules to the resolved source

`sourceP` and `sourceQ` above are written by hand. [Resolution.lean](Resolution.lean) starts one step earlier, at named module syntax. Its reference resolver follows each global name to a declaration and produces a graph whose lexical references are de Bruijn slots. For `p.map-cr` and `q.first-line`, lowering that graph yields the term decoded from `p.blc8` and `q.blc8`, so both resolved programs satisfy `StreamCorrect`. `pFromModules`, `qFromModules`

The module text comes from [sources/](sources/) and from this checkout's `lib/core/streams.esk` and `lib/core/list/transform.esk`. Each entry reaches seven declarations beyond itself: five stream operations in `core.streams`, plus `stream-map` and `normalize-cr` for P, or `prefix-through` and `line-end?` for Q. `pDependencies` and `qDependencies` fix those sets exactly. `core.list.transform` is required for loading and supplies no reachable definition.

| Property | Theorem |
|---|---|
| The resolver finds a graph at some search depth exactly when the module environment is admitted, the declaration is exported and its body has a finite derivation | `exportCorrespondence` |
| Every sufficiently large search depth finds that graph, and the graph is unique | `complete`, `uniqueGraph` |
| A lexical reference lowers to the level of its nearest binder | `firstBinder`, `lowerLocal` |
| An imported name expands in its defining module's environment, whatever the caller binds | `importedBinding`, `definitionSite` |
| A successful entry lowers to a closed term | `entrySound`, `entryClosed` |

Controls, each a checked theorem: shadowing in a `let` and of a function's own name; identically defined functions from two providers give different graphs; a forged capture of a private global is refused; an ambiguous or private name is refused; a stale import after a rename is refused (`staleRefused`); a consistent rename changes the graph and leaves the code unchanged (`renamePreservesCode`); removing the transitively required library refuses Q (`missingTransitive`); changing the imported predicate application changes the packed bytes (`changedImportedCode`).

For the last control, Lean computes the changed 181-byte file itself. The replay requires its SHA-256 to equal `5b69180c8419ceaf977590a28634f62264a6231ee75cd84eea9cbd20d45ca1a2`, recorded from a build of the same change by the external compiler.

The workflow also runs on changes to the two library modules. A change to `stream-map` or the stream primitives that alters the lowered term fails `pFromModules` or `qFromModules`. That is the intended signal: the packed files would no longer be the compilation of the library.

## What survives across an interaction

The relation `Residual.Related` identifies the target closure at a source cut. [Cursor.lean](Cursor.lean) and [Filters.lean](Filters.lean) state what each interaction preserves:

| Theorem | Statement |
|---|---|
| `initialCursor` | The closure of each decoded file is related to the empty cut. |
| `writeCursor` | After an emitted byte, the closure returned as the cell tail is related to the source after that byte. |
| `requestCursor` | When the target requests input, the writer is open. Supplying a byte or EOF preserves the relation with the open tail filled. |
| `doneCursor` | Completion exhibits the encoded empty list. |
| `productiveCursor` | At a related cursor the next reply exists, is unique and equals the source's reply. |
| `lookTerminates` | Internal reduction at an observation is accessible under the deterministic transition relation. No infinite silent alternative exists at that boundary. |
| `internalResidual` | At every internal state reached during an observer query, the same terminal result stays reachable and internal evaluation terminates. |

`pFileCursor`, `qFileCursor` and `pqFileCursor` start each relation at the closure of its decoded file. `pFileCorrect`, `qFileCorrect` and `pqFileCorrect` give the all-prefix statement for the decoded files. If a query forces the open tail or runs past the end, a neutral head cannot read back as the closed lambda that a successful answer requires. This gives both directions of the contract, including refusal of an incorrect proposed byte.

The only exhaustive byte calculation checks that folding eight encoded bits recovers each of the 256 octets. The mapper and prefix routines admit other callbacks whose compiled behavior meets the stated per-octet premise. The proof discharges that premise for the carriage-return mapper and the line-feed predicate.

## Where strict source evaluation and the target differ

Two results bound the claim.

**In Lean.** `completed_outputs_insufficient` in [Interaction.lean](Interaction.lean) exhibits a source probe and its EOF-strict wrapper that agree at every output position on every completed input. Against a client that waits for each echo before sending more, the wrapper blocks after the first byte and the original finishes. Equality on completed inputs therefore does not establish equality of interaction.

**Recorded, not replayed here.** [strict-let.esk](strict-let.esk) binds `(stream-cdr s)` to an unused local and returns a singleton holding the first byte. Native Eshkol v1.4.0-connection at `-O 1`, given the byte `41` with the writer held open, consumed it, waited, and returned `41` only after EOF. The 467-bit BLC8 lowering of the same source returned `41` with the writer still open. Reproducing this needs the external compiler, so this directory records the observation and its digests and does not gate on it.

| Recorded subject | SHA-256 |
|---|---|
| `strict-let.esk` | `16f0058c0d39e44f4fd0eca547c5c4cc6bd670508f59e7817ca17e0c64591bca` |
| Native compiler executable | `e6031e07c7a353f94271a7e23efdba547306c57d9a4ced28c81670795bf42a0b` |
| Native strict-let executable | `1897cda37314240e6a5ff4928e09421d617e3b83afaaabad345b44ca2430ca15` |
| Packed strict-let artifact | `9fb4b7082119e16723d16dc1ff095b101ba44cc063afabbc7dc8d174a696bdca` |

A general source theorem needs a premise justifying each elided strict evaluation, or a lowering that preserves the required demand.

## An eager lowering that preserves the demand

The compact lowering above elides the unused `(stream-cdr s)` of [strict-let.esk](strict-let.esk). A second lowering passes every source function a return continuation, evaluates operands and `let` initializers before the body, and returns a thunk for `delay` without entering it. The external compiler produced both lowerings of each source. This directory holds the packed files, and the replay starts from their bytes.

| Source and entry | Compact | Eager |
|---|---:|---:|
| P, map CR to LF | 1,225 bits, `p.blc8` | 1,748 bits, `eager-p.blc8` |
| Q, inclusive first line | 1,000 bits, `q.blc8` | 1,536 bits, `eager-q.blc8` |
| Q after P, linked | 2,233 bits, `pq.blc8` | 3,292 bits, `eager-pq.blc8` |
| `strict-let.esk`, `probe` | 467 bits, `compact-let.blc8` | 778 bits, `eager-let.blc8` |
| [strict-diverge.esk](strict-diverge.esk), `probe` | 369 bits, `compact-loop.blc8` | 395 bits, `eager-loop.blc8` |
| `strict-diverge.esk`, `deferred` | 369 bits, `compact-deferred.blc8` | 404 bits, `eager-deferred.blc8` |
| `strict-diverge.esk`, `scoped` | 861 bits, `compact-scoped.blc8` | 956 bits, `eager-scoped.blc8` |

**The distinction, now checked.** [Strict.lean](Strict.lean) defines a strict source machine with application, binding, branching, recursion, promises and the stream primitives. Its transitions separate internal work, receipt of a byte or EOF, a blocked request and return. `CorrespondsAt source target i` says that the source has a finite run giving reply `r` at output position `i` exactly when the target has a derivation of `r` there.

| Input available to the strict-let probe | Source and `eager-let.blc8` | `compact-let.blc8` |
|---|---|---|
| Empty, writer open | Request input | |
| Empty, EOF | Complete | |
| `41`, writer open | Request input | Emit `41` |
| `41`, EOF | Emit `41`, then complete | Emit `41` |
| `41 42`, writer open | Emit `41`, then complete | |

`strict_let_contract` proves the middle column for every finite prefix, either writer state and every output position. Heads and residual tails are symbolic in that proof; only the eight-bit wire arithmetic is enumerated. `compact_let_open` derives the right-hand reply for `41` with the writer open, and `compact_disagrees` concludes that the compact file does not correspond to the source there. The observation recorded in the previous section is thereby a kernel-checked statement about the packed bytes.

**An unused diverging initializer.** `probe` in `strict-diverge.esk` binds a non-terminating call to an unused local. The source machine never replies (`Source.loop_never_returns`). The term decoded from `eager-loop.blc8`, applied to the empty input, reaches a repeated residual after 14 head contractions and repeats every six thereafter, so it has a successor at every fuel (`loop_forever`, `loop_correspondence`). The compact file completes (`compact_loop_open`, `compact_loop_closed`).

**Explicit delay and lexical scope.** `deferred` wraps the same call in `delay`. Both lowerings return the input (`eager_deferred_open`, `compact_deferred_open`), and `delay_creation` shows that creating a promise takes two transitions and does not enter its body. `scoped` shadows a variable inside an unused initializer; both lowerings emit the outer value.

**Continuations in general.** For any target initializer, `eager_return`, `eager_demand` and `eager_divergence` show that installing a continuation preserves the preceding silent path to a return, to a request, or to arbitrarily many internal steps. `erase_observation_iff` gives the condition under which an initializer may be dropped: if it returns a value on a finite path with no observer dispatch, discarding it exposes exactly the same next port or terminal state.

**All prefixes for the eager filters.** [Eager.lean](Eager.lean) proves for the terms decoded from `eager-p.blc8`, `eager-q.blc8` and `eager-pq.blc8` the same three properties that hold for the compact files: `StreamCorrect`, a derivation of the specified reply at every prefix, writer state and output position, and equality of the observation function with the specification. `pCorrect`, `qCorrect`, `pqCorrect`

| Property | Theorem |
|---|---|
| Each eager file decodes to the term the theorems are about | `eager_p_decode`, `eager_q_decode`, `eager_pq_decode` |
| Linking the two eager files gives the third | `EagerFiles.linked` |
| The two lowerings of P, of Q and of the linked pair have equal observations | `compactAgreement` |
| A single client, and two clients joined by a pipe, cannot distinguish the eager files from the specification | `clients`, `separatedClients` |

Two lowerings of one source that differ in size and in reduction strategy are thus proved observationally equal where the source has no unused strict work, and proved different where it has.

**Hints.** [lowering.py](lowering.py) parses the packed files into Lean terms and writes the weak-head derivations. It is not trusted: Lean checks every derivation, about 12,800 declarations. The five additional false statements for eager lowering are the compact probe's reply presented as a request, the eager probe emitting before its second cell, a changed bit in `eager-let.blc8`, the eager and compact line filters as one file, and the linked eager filters one bit shorter.

**Axioms.** The 19 first-reply derivations and `delay_creation` use `propext` alone. `eager_return`, `eager_demand`, `eager_divergence`, `erase_observation_iff` and `loop_forever` add `Quot.sound`. The remaining 13, including `strict_let_contract` and every all-prefix theorem, also use `Classical.choice`.

**Not claimed.** The source machine and the probe models in `Strict.lean` are written in Lean and are not parsed from the `.esk` files. No theorem covers the external compiler, a general simulation for every source expression, sharing between repeated forces, or cost. Selecting which eager evaluations may be dropped is a separate matter and is not part of this directory.

## NUL-delimited records

`first-nul-record` emits the first record of a NUL-delimited byte stream,
including its terminating NUL. For example, on `65 10 66 0 67` the output is
`65 10 66 0`. After the NUL it completes even if the writer remains open.
Before the delimiter an open tail requests input and EOF completes the record.

The resolver reads [record0.esk](sources/record0.esk), the imported prefix helper and
their library dependencies. `record0FromModules` identifies the compiled term with
the decoded [1,002-bit file](record0.blc8) and proves `StreamCorrect` for every
finite cut, output position and proposed answer. `record0Dependencies` checks the
reachable declarations, including the module's private predicate. The replay
also asks Lean to identify the resolved NUL reader with the LF artifact and
requires rejection. The native gate tests both open and closed input, a caller
that shadows the private predicate name, and all 256 octet values.

## Native evaluation of the sources

The theorems above are about packed terms and a specification written in Lean. A separate gate runs the Eshkol sources themselves and compares them with that specification.

```sh
BUILD_DIR=build bash scripts/run_blc_stream_native_gate.sh
```

[Rows.lean](Rows.lean) evaluates the specification of P, of Q and of Q after P on every input over `41`, `0d`, `0a`, `ff` of length at most three and on four longer inputs, with the writer open and closed, at every output position up to one past the input length. That is 2,580 rows, committed as `tests/fixtures/blc/stream-rows.txt`. The replay fails unless the committed rows are exactly what Lean prints.

[blc_stream_native_test.esk](../../tests/stdlib/blc_stream_native_test.esk) loads [sources/p.esk](sources/p.esk), [sources/q.esk](sources/q.esk) and `strict-let.esk` as ordinary modules over the stock `core.streams`. It presents each finite input as a stream whose tail past the available bytes is empty when the writer has closed and otherwise raises a demand for input. It requires the reply at each position to equal the row, on JIT and AOT with identical output.

Since `pFileCorrect`, `qFileCorrect` and `packedCorrespondence` equate the packed files with the same specification, the native sources and the packed files agree on these rows.

The test also fixes the native replies of the strict-let probe by hand: with one byte available and the writer open it demands input; with the writer closed or a second byte available it emits the first byte and completes. This is the strict behaviour that the compact packed file does not have.

This gate observes the sources in one process, with a demand modelled as a raised condition. It does not run them against an operating-system pipe, so the recorded observation above stays recorded. Agreement is on the row corpus; it is not a proof about the native compiler.
## Higher-order realizers

The eager filters above are whole programs. [Realizers.lean](Realizers.lean) separates the stream operation from its callback. `Map` is one closed term. Applied by ordinary BLC application to any closed term that realizes a byte function `f`, it yields a closed program that maps `f` over the stream. `Through` does the same for a byte predicate and the inclusive prefix. `Compose` is `λg f x. g (f x)`.

| Statement | Theorem |
|---|---|
| For every `f : UInt8 → UInt8` and every closed callback realizing it in every environment, `Map` applied to the callback is closed and corresponds to `mapCut f` on all prefixes | `map_realizes` |
| The same for a predicate and `throughCut` | `through_realizes` |
| Applying the packed constructor file to a packed callback file yields the packed application | `applyFiles_correct`, `apply_map_file` |
| Composing two realizers realizes the composite function | `composeCallback` |
| Mapping once with the composite callback and linking two mapped terms have equal observations | `map_composition` |
| A callback that diverges realizes no byte function | `Providers.diverge_rejected`, `rejected` |

The function is arbitrary and the callback is a hypothesis: `map_realizes` assumes no finite test of the callback. "Realizes" is the relation `Residual.mapper` used by the filter proofs: on every closure representing an octet, the callback returns a closure representing the result. The correspondence is `Eager.Correspondence`, so it includes `StreamCorrect`, a derivation of the specified reply at every prefix, writer state and output position, and equality of the observation function.

**Files.** [realizers/](realizers/) holds the three constructors and five callbacks, 181 bytes in total. The constructors are the packed Lean definitions; `Map`, `Through` and `Compose` depend on no axioms. The constant-zero callback encodes `λ_. Code.byte 0`. The external compiler produced the other four callbacks from separate lambda expressions, namely identity, inversion of the high bit, the test for an octet below 128, and `λb. (λx. x x) (λx. x x)`. Lean checks that each file decodes to the term its qualification is about.

Lean checks 12 packed applications against recorded digests using `applyFiles`. The file theorems establish all-prefix correspondence for the identity, flip, inclusive prefix, double flip and both orders of the zero and flip callbacks. Application adds an application node. Lean rejects simple file concatenation as a substitute.

**Run on Eshkol's evaluator.** A gate evaluates the same applications with `blc-run-bytes` from `core.blc_bytes`, on JIT and AOT:

```sh
BUILD_DIR=build bash scripts/run_blc_stream_realizers_gate.sh
```

It reads the eight terms as bit strings from `tests/fixtures/blc/realizer-rows.txt`, which the replay requires to equal the Lean terms. Over all 256 octets the identity map returns its input, the inversion map inverts the high bit, and the composite map and the link of two inversion maps both return the input. A double flip cannot detect swapped arguments. On input `41` (hex), zero followed by a flip emits `80`, while a flip followed by zero emits `00`. The prefix stops inclusively at the first octet below 128. The diverging callback is never called on empty input; on one octet the evaluator exhausts its work limit and reports no byte.

**Recorded, not replayed here.** The original seven applications (before adding the zero callback) were run on an independent evaluator outside this repository (Tromp's `uni`, source SHA-256 `233962024ab92f3523db2e0bd6c77dbff2550088d64258bdf7bc20a740996b6f`). All 256 octets gave the outputs above. A client that waits for each reply before sending the next octet received `7f 00 80` for `ff 80 00` from the inversion map, and saw the prefix program exit after `ff 80 00` with its writer still open. With the diverging callback and one input octet that evaluator produced no output and terminated abnormally.

**Axioms.** The three constructors use none. `applyFiles`, the operator lemmas, `composeCallback`, `idOK`, `zeroOK` and `diverge_rejected` use `propext`; `flipOK` and `lowOK` add `Quot.sound`. The realization, composition and file theorems also use `Classical.choice`. The replay pins 45 reports.

**Not claimed.** The five callback qualifications cover these particular terms. No theorem says that a callback compiled from Eshkol source realizes its source function; that is a hypothesis of `map_realizes` each caller must discharge. Cost, sharing and process scheduling are outside the observation relation. The composition law is stated for these executable objects and this observation relation; no universal property is claimed.

## Controls

The replay requires Lean to refuse a changed bit in `p.blc8`, the claim that linking P then Q yields the file for Q then P, a mapper one bit shorter than 1,225, a stale import presented as resolved, and a renamed export presented as the same graph. `Core.lean` also runs three machine observations on the linked term with an open writer at elaboration time.

## Axioms

| Theorems | Axioms reported by `#print axioms` |
|---|---|
| `streaming_correct`, `definitionSite`, `importedBinding`, `firstBinder`, the three resolver `Controls` theorems other than `refusesWrongCapture`, `staleRefused`, `missingTransitive`, `renamePreservesCode`, `changedImportedCode` | `propext` |
| `lowerScoped`, `compileClosed`, `entrySound`, `entryClosed` | `propext`, `Quot.sound` |
| The other 30 pinned theorems, including every packed-file and module-to-file statement | `propext`, `Classical.choice`, `Quot.sound` |

The replay fails when any report differs from its pinned list.

## Scope

**Index convention.** All terms are `Verificatum.Lazy.Term`, zero-based. No statement here concerns `core.blc`'s one-based representation or any Eshkol executable.

**Resolved source.** The core language covers lexical functions, curried application, single bindings, conditionals, explicit delay and self recursion.

**Resolution.** The theorems concern the Lean reference resolver on the admitted module forms: `require`, `provide` and `define` with the expressions above. Reading text into that syntax is done by [resolution.py](resolution.py) and is outside the kernel. Filesystem module selection, import aliases and refinement of Eshkol's own resolver or of any compiler's resolver are not claimed.

**Fuel.** Logical fuel is existential at each observation. No cost bound is stated.

**Hosts.** The theorems concern the model's observer. Delivery by an operating-system pipe, arbitrary schedules and I/O failure are outside the claim. The two link orders are both checked as artifacts. The composition theorem is stated for Q after P.

## Certified erasure of unused initializers

The eager lowering evaluates every `let` initializer, used or not. [Selective.lean](Selective.lean) defines a checker for one rewrite: removing an unused initializer at the outer binding of a unary stream entry. The checker takes the original packed file, the proposed file and a certificate naming the stage and the evidence that the initializer returns without input. Evidence is one of three forms: an octet literal, construction of a closure, or the identity function applied to an octet literal.

| Statement | Theorem |
|---|---|
| The admitted binding reaches its continuation silently, for any environment and argument stack | `administrative`, `identityAdministrative`, `discharge` |
| An admitted value returns, and discarding it does not change the strict source observation | `valueReturns`, `valueErasure` |
| If `check` accepts, both files decode, each satisfies `StreamCorrect` for the stage, and their observations are equal | `checked` |
| After any emitted prefix, the eager P, Q and linked files have a finite next reply | `EagerCursor.mapper`, `through`, `linked` |

[selective/controls.esk](selective/controls.esk) holds eleven entries, and `selective/*.blc8` their eager lowerings, produced by an external compiler and pinned by digest. Lean decides every one by evaluation:

| Entry | Initializer | Decision |
|---|---|---|
| `pure` | `65` | accepted, equals `plain` |
| `deferred` | `(delay (stream-cdr s))` | accepted, equals `plain` |
| `computed` | `((lambda (x) x) 65)` | accepted, equals `plain` |
| `guarded-p` | `19`, around the CR mapper | accepted, equals `eager-p.blc8` |
| `guarded-q` | `(delay (spin s))`, around the LF filter | accepted, equals `eager-q.blc8` |
| `requesting` | `(stream-cdr s)` | refused: it requests input |
| `divergent` | `(spin s)` | refused; Lean also proves it has no finite head |
| `callback`, `benign-callback` | a call through an unknown function | refused, including the one that returns |
| `live` | a used binding | refused |

Six more refusals vary the first accepted submission. They change the stage or octet, extend either file, leave the original unchanged, or substitute the eager mapper for the identity body. For the last case, Lean checks `refuse_wrong_body` by `rfl` and the replay pins its axiom report. A misspelled file name in that theorem fails the build.

[select_unused.py](select_unused.py) proposes the rewrites and is untrusted. The replay requires its five proposals to be byte-for-byte the separately compiled bodies and requires it to decline the five retained entries. Acceptance is by the Lean checker alone.

Lean must also refuse five false statements: an input-requesting initializer, a diverging one and an unknown callback as erasable, a certificate for another stage, and a rewrite to a different body.

**Scope.** The checker admits this one rewrite on these entry shapes. It is not a general dead-code elimination, has no branch rule, and infers nothing about callbacks. It runs on packed files after resolution. No compiler performs the rewrite here; the claim is that an accepted pair is observationally equal.

## A plan as a free word

[plans/plan.esk](plans/plan.esk) is one Eshkol definition:

```scheme
(define (plan compose identity a b)
  (compose (compose a a) b))
```

[Plan.lean](Plan.lean) admits expressions built from two generators, an identity and binary composition, and interprets them in any carrier. Lean checks that rendering its admitted expression reproduces `plan.esk` byte for byte (`admittedSource`).

| Statement | Theorem |
|---|---|
| The plan reifies to the word `aab` | `aab` |
| A map preserving identity and composition commutes with interpretation | `natural` |
| Folding a word preserves concatenation, is unique, and recovers the interpretation of the expression it came from | `liftAppend`, `liftUnique`, `recovery`, `actionRecovery` |
| Folding a word over `Compose` with callbacks that realize byte functions realizes the composed function; so does the expression's own association | `callbackOK`, `directOK`, `mappedPlan` |
| Two expressions with the same word give equal mapped stream observations, though their terms differ | `equalWords`, `associationDistinct` |
| The Church term of any word acts as that word in any carrier with a representation relation | `churchOperator`, `churchOK`, `mappedChurch` |
| Running an encoded word on append actions recovers it; a family natural in the free action is the action of its recovered word | `recoverEncoded`, `parametricWord` |
| The Church word applied to letter appenders writes the word, then copies its input | `spellCorrect` |
| `aab` sends every octet to 128 and `baa` to 0 | `orderControl` |

The Church form of `aab` is `λa.λb.λx. b (a (a x))`, 25 bits, four octets: [plans/church-aab.blc8](plans/church-aab.blc8). Five packed files are bound to their Lean terms, and five consumers have the all-prefix correspondence of the eager section: the fold over `Compose`, the expression's own association, the Church word applied to the generators, the reversed word, and the spelling program.

### Native gate

```sh
BUILD_DIR=build bash scripts/run_blc_stream_plan_gate.sh
```

The gate runs `plan.esk` itself, on JIT and AOT. Given the operations of `theory-free-model` for the monoid theory, the plan returns `(a a b)`. Given byte functions it returns 128 at 37, directly and through `free-model-lift`. Given the BLC operations it builds a term. The native word then drives a fold over the decoded constructor terms, and the result must equal the Lean term bit for bit before `blc-run-bytes` runs it. Thirteen checks.

**Scope.** `admittedSource` is a certificate for this one expression and its grammar, not for an Eshkol reader or compiler. The general laws are proved of the Lean interpretation; the gate establishes that the library's free model and the evaluator agree with them on this plan. Reification keeps order and multiplicity and forgets association, identity insertions and sharing. Nothing is claimed about allocation or time.
