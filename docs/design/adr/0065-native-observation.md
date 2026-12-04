---
kind: explanation
status: current
owner-area: runtime
since: v1.4.0-connection
sources:
  - lib/core/fibers.esk
  - lib/core/logging.esk
  - lib/core/metrics.esk
  - lib/core/runtime_regions.cpp
  - scripts/run_compiler_assurance.py
  - verification/lean-kernel/replay.py
---
# ADR-0065: Native observation and execution evidence

- Status: proposed
- Date: 2026-12-02

## Decision for review

**Native observation** means that Eshkol defines what an event means at the point where its compiler or runtime can establish what happened. This principle applies equally to compilation, JIT, AOT and VM execution. Each event kind names the transition, the component that can attest to it, and the identities and units that let another program interpret the record. An independent checker can then decide which claims the retained evidence supports.

When a resident region closes, the region owner can report the close. A pool can subsequently report returning a backing block to the allocator. A verifier checking whether that block was returned needs its identity and the second transition. An OpenTelemetry exporter can project either native observation into a span. A span for the close alone leaves the return unverified.

The decision requested here is whether Eshkol should own this vocabulary and require each instrument to demonstrate its meaning to an independent consumer. The storage ABI, individual event families and hosted integrations have separate review points below.

**Eshkol Observatory** is a proposed collective name for the instruments that record compiler and runtime behavior and the tools that reconstruct and independently check it. The maintainer can adopt that name for developer documentation independently of the technical decision.

## What exposed the gap

| Observation available to a consumer | What the experiment found | Contract it motivates |
|---|---|---|
| A log message and the current trace ID | Two cooperative fibers sharing one worker could log under each other's trace after a yield. A fixture with distinct trace IDs exposed the attribution error. [Fiber logging regression](https://github.com/tsotchke/eshkol/pull/983) | The activation owns its context across a yield. A worker ID alone cannot identify it. |
| A live-stack counter back at baseline | Suppressing terminal coroutine release in a test mutant left the existing scheduling assertions green. The retained alias still satisfied `coroutine?`. [Lifecycle regression and negative control](https://github.com/tsotchke/eshkol/pull/982) | Stack release, handle invalidation and cleanup of an owned port are separately observable transitions. |
| A scrape of cumulative histogram buckets | A concurrent native scrape returned a finite bucket larger than the infinity bucket. A reader can catch this from the scrape itself. | An aggregate needs a defined snapshot boundary and a consistency check whenever several fields describe one measurement. |
| A well-formed compiler assurance receipt | A coherent replacement of an enum member could pass a structural check. Replaying the gate against the named source exposed the substitution. [Closed-enum replay](https://github.com/tsotchke/eshkol/pull/986) | Bind a verdict to its subject and reconstruct the observation from a separately trusted source. |

Logging still serves a human investigating a failure. Coverage answers whether a construct executed on a named engine. Assurance receipts preserve a checker's judgment. Each is a useful input. A native observation becomes necessary when two executions look identical through those inputs and the consumer's claim has different answers.

## Event identity, causality and resource units

Each capture declares a schema version, execution ID, writer stream ID, enabled event families and capture policy. One writer issues increasing ordinals within its stream, before selecting rows. An invocation is scoped by execution and stream. At a handoff, the receiving writer records the sending invocation explicitly. A continuation capture can have several later resumes, each with a fresh invocation and a link to the capture. A reused worker or destination needs a fresh identity or generation. Timestamps can align displays. A claimed causal edge across writers requires a recorded handoff.

The following entries specify the initial meanings candidates must preserve. Numeric event IDs and wire encoding require a reviewed registry. Each addition names its emitting owner, payload, units, and a workload that distinguishes it from a neighboring event. An incompatible meaning receives a new identity.

| Family | Owner and observation boundary | Quantity or identity |
|---|---|---|
| Compilation and execution | Compiler pass entry and return, successful object publication, actual JIT or VM entry, and invocation of a built AOT artifact | Build and artifact identities, compile and run IDs, engine. A source location needs a mapping tied to that build. |
| Scheduling and control | Scheduler commits a switch, worker installs a submitted task, continuation resumes, or an activation unwinds | Outgoing and incoming context IDs, parent invocation, saved stack size in bytes where measured. Restore the previous worker context on exit. |
| Arena and pool | Allocator acquires or reuses backing, returns a block to the pool, or hands it back to libc | Requested bytes and backing bytes separately. Pool return ends the borrow while preserving capacity for reuse. Resident-set size requires a separate process measurement. |
| Evacuation and residence | Region owner commits or refuses an evacuation, opens a resident region, compacts it, or closes it | Root count, committed or attempted object-copy count, backing bytes and used bytes as applicable. A refused attempt contributes zero committed copies. |
| Checker and publication | Checker completes for a named subject, or an owner publishes or delivers a result to a named destination generation | Checker, premises, subject and result references, attempt and generation. A failed gate on an intentionally faulty input can yield a passing test control. Preserve both outcomes. |

Compiler, scheduler and allocator hooks should copy bounded scalar values while the owner still knows the transition. A later formatter cannot safely dereference a captured arena pointer. External trace parents are correlation data. Admission, proof discharge, release decisions and resource grants remain with the named checker or policy owner. [Source identity](0000-unified-trajectory.md) · [Region ownership](0001-oalr-concurrent-resident.md) · [Fiber context](0030-stackful-coroutines-for-fibers.md) · [Proposed verifier boundary](0061-eshkol-verificatum.md)

## Capture and the claims it supports

| Mode | Producer contract | Valid consumer question |
|---|---|---|
| Compiled out | Erase hooks and operand evaluation. No observer allocation, symbols or collector dependency. | Does the baseline workload produce the same result and resource-limit outcome? This mode supplies no event history. |
| Aggregate | Count every admitted event by kind. Declare the scope, reset point, snapshot rule and any saturation. | How many switches did this writer observe during the sealed interval? Counts alone cannot identify which fiber resumed. |
| Sampled | Count admitted events and select ordinals 1, 1 + stride, 1 + 2 × stride, and so on, subject to capacity. Report policy skips and capacity loss separately or make each derivable. | Which contexts appear in the retained subsequence? An omitted transition remains possible. |
| Bounded exact-local | Select every admitted event, retain a bounded prefix, and count selected rows lost. Full storage allows the computation to continue. | Did a release follow its matching acquisition within the declared scope? A complete-history answer needs every relevant writer and transition. |

**Sufficiency is relative to the question.** Consider two parked fibers holding 4 and 37 tokens, with one token free. Each holds its tokens until it reaches its peak, then releases them. With peaks of 5 and 42, granting the short worker lets both finish. With peaks of 6 and 38, the long worker must receive the first grant. The three visible counters are identical. Even a perfect copy of them cannot distinguish the safe choices. For these two workloads, one additional observation suffices: whether the short worker can finish on the next grant. This is a bounded counterexample to a counters-only admission rule. It also gives instrumentation authors a test for a proposed summary.

For a complete-history claim, the verifier needs an independently specified scope of expected writers, their start and terminal records, schema, sequence bounds, loss state, and any handoff edges the claim uses. A sealed, lossless stream from one worker cannot establish that a second worker reported. A missing terminal, saturated count or unknown required event makes the affected claim inconclusive. A counterexample fully contained in a retained prefix may still refute an invariant.

The replay binds raw evidence to the input, artifact, producer revision and capture policy, then checks the claimed property using an independently defined expectation. A digest identifies bytes. Establishing who produced them or whether they belong to this campaign needs a trusted recorder or authenticated provenance. ICC can index the evidence and its scope. An offline OTLP reader can project an allowlisted subset, and a hosted collector can forward it to Grafana. The original bytes and the local verifier's decision remain available if projection fails. [Assurance policy](0010-closed-loop-assurance.md) · [Offline OTLP reader](https://github.com/tsotchke/eshkol/pull/985)

### Execution outcome and evidence completeness

The runtime reports the outcome of the computation. The verifier determines whether the retained events cover the scope required by a particular claim. A result that reports on an execution must preserve both values independently through storage, replay and projection.

| Runtime outcome | Evidence for the requested history | What the consumer can report |
|---|---|---|
| Succeeded | Complete | The computation succeeded and the verifier can check the requested history. Completeness alone does not establish the invariant. |
| Succeeded | Incomplete | The computation succeeded. The consumer can report supported observations, such as a sealed per-kind count, and identify the gap in the history. |
| Failed | Complete | The computation failed. The complete event sequence is available to diagnose the failure and check the invariant. |
| Failed | Incomplete | The computation failed. The consumer reports the execution error and the diagnostic gap separately. |

These four cases assume an independently known runtime outcome. If the process disappears before reporting one and the supervisor cannot establish it, record the outcome as unknown. A missing terminal event establishes a gap in capture. It cannot supply the process exit status.

An exporter carrying an execution result must encode the outcome, the evidence scope and its completeness so a reader can recover them. If the destination cannot express the distinction, the exporter must report that limitation. Transport success describes delivery. A rejected export is an exporter error and leaves the local outcome and evidence verdict intact.

### Worked example: a resident owner closes

In a prototype run of the DBSP resident workload, the workload passed its own readback checks and the observer counted open, compact and close events. The writer filled its exact-local buffer before it sealed. An offline reader could still report the totals for that writer. Asked to reconstruct the full sequence of lifetimes, it had to report **incomplete**. Replacing the missing suffix with an OTLP export of the same counters would leave exactly the same ambiguity.

This gives three consumers different jobs. A profiler can display the count with its scope. An assurance gate requiring complete owner histories must propagate the incomplete result. A resource governor deciding whether it may reuse a block must consult the allocator that owns the block. The close event is a clue for diagnosis. The allocator's current ownership record governs reuse. [Resident-owner workload](../../../tests/stdlib/dbsp_resident_test.esk)

## Native storage and compatibility

One caller owns one single-writer buffer. Initialization checks the version, size and alignment before writing. A second begin on an active writer fails without disturbing the capture. The owner seals at quiescence, copies rows before worker exit or reuse, and fences outstanding children before starting another generation. A hosted adapter may use thread-local storage for the active writer. A freestanding caller supplies storage explicitly. Raw C padding, pointers and live runtime handles have no portable evidence encoding.

**ABI decision for a separate implementation review.** Prefer a size/alignment query and checked initialization for a requested ABI major. A frozen public structure with a new major for every incompatible layout is also viable. In the prototype, adding one event counter moved the first row from byte 248 to 256 on both tested architectures. A versioned symbol with unchecked old storage would still let the callee write at the wrong offset. Exercise an independently compiled old-header client against the new runtime and require either safe operation under the agreed layout or refusal before the first write. Also specify how an installed C or Scheme client discovers an unavailable capture feature. Keep the serialized schema independent of in-process storage so an offline reader can continue to interpret older captures. The architecture can be reviewed before assigning permanent field offsets or event numbers.

## Performance and isolation

Hot hooks have a fixed storage budget per writer, bounded work per event, zero heap allocations per append and zero synchronous exporter calls. An enabled binary with an inactive worker is a separate measurement arm because it may reserve thread-local storage. Copying, sealing, replaying and exporting have costs of their own. An exporter runs after capture and reports delivery errors to its caller. Local replay must work without the SDK, a collector, a wall clock or network access.

Each hook proposal should declare its target workload and acceptable time and memory overhead **before** timing it. Compare a stock build, compiled-out hooks, enabled but inactive, and each active mode using identical inputs and public limits. Report paired timings and spread, bytes reserved per writer, maximum participating writers, rows issued/retained/lost and bytes exported. Verify observable outputs and budget refusals in every arm. Timed benchmarks run by explicit invocation. A fixed per-event storage cost alone gives no bound on total memory without a writer-count budget.

## Delivery order and acceptance

| Independently reviewable change | Dependency and test that earns it |
|---|---|
| Existing receipts, projection and logging | Can proceed on existing public APIs. Recompute closed-enum verdicts at the supplied source revision and reject a coherent substitution. Match the offline projection against an independent decoder. Run two fibers with different trace IDs on one worker. |
| Caller-owned native capture | Depends on the storage decision. Issue 300 events into 256 slots. Exact-local retains 1–256 and reports 44 losses. At stride three, retain 100 rows ending at 298 with zero capacity loss. A compiled-out side-effecting test operand stays unevaluated. Reject incompatible storage without writing. |
| Compiler and engine events | Depends on native capture. Compile and run the same program in AOT, JIT and VM. Bind the produced AOT artifact to its run, verify the expected engine entry, and compare output to an independent reference. Substitute a different artifact and require replay to refuse the attribution. |
| Activation and scheduler events | Depends on native capture. Exercise fiber yield, normal return, exception, cancellation and repeated continuation resume. Check ownership after each switch and worker reuse. Drop a handoff and require replay to withhold the parent attribution. [Multi-shot continuation](../../../tests/continuations/generator_multishot.esk) |
| Allocator and resident-region events | Depends on native capture. Drive real promotion and rollback, then open, compact and close a DBSP resident owner. Compare committed effects with the owner's readback. Test pool reuse versus free. Force a truncated stream and require the complete-lifetime claim to become inconclusive. [Promotion failpoint](../../../tests/core/region_promotion_failure_test.cpp) · [Resident workload](../../../tests/stdlib/dbsp_resident_test.esk) |
| Independent evidence and hosted consumers | Add claim-specific replay with each producer. Remove a writer, replace a receipt, and supply a stale destination generation. Check the verdict for each affected claim. Qualify every execution-result projection against the four outcome/completeness cases above. |

For the projection test, run a workload that returns normally and one that raises a known error. Run each with enough capacity for its history, then with a buffer small enough to lose a required event. Have a supervisor record the actual outcome and join the writer so all four captures can seal, including the two reporting loss. Decode the exported result independently and compare both fields with the supervisor outcome and the replay verdict. As a negative control, replace the two fields with a single success flag: the decoder must reject the ambiguous result. Repeat with the collector disconnected and with delivery rejected. The exporter reports its delivery outcome separately and the local records remain readable in all four cases.

For review, the unit of adoption is one event family and one consumer claim. An event-family proposal should record its owner, transition, units, identity lifetime, affected backends and capture cost. Its verifier should distinguish two named executions, identify the cheapest sufficient capture mode tested, and include a control that defeats the claim. An engine that lacks the hook advertises that family as unavailable so a reader can distinguish missing coverage from a measured zero. Maintaining the vocabulary and running those controls is the continuing cost of this decision.

### Research extensions

The initial commitment ends with the native contract, bounded capture and independently reviewable producers and consumers. The same records make a further question testable: for a given decision, which histories must a consumer distinguish, and what does it cost to acquire and retain the distinguishing observation? Research on query-specific capture, historical provenance across failures and acquisition cost can use these primitives under separate proposals. Existing offline receipt readers remain usable throughout that work.
