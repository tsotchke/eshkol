# Eshkol Standard Library — v1.2-scale surfaces (API Reference)

**Version**: Current as of 1.3.5-evolve (original v1.2 surfaces closed out 2026-05-20, base 2026-05-01). The audience is implementers and library authors writing against the public stdlib surface; the scope is the modules added or significantly expanded in the v1.2-scale cycle. For the **complete, per-module v1.3.5 stdlib API reference** (every provided symbol of every module with run-verified examples), see [`reference/stdlib/INDEX.md`](reference/stdlib/INDEX.md).

This document is a source-verified reference for the v1.2-scale public surfaces, still current in v1.3.5-evolve. Every signature, default, and edge case below is read directly from the implementing `.esk`, `.c`, or `.cpp` file. Every example exercises only symbols listed in the corresponding `(provide …)` block or in the codegen builtin table. Where a feature listed in [`CHANGELOG.md`](../CHANGELOG.md) under the v1.2 "finalises the v1.2 stdlib" line does not exist under its CHANGELOG name, the actual file and module name are given inline.

---

## Table of contents

1. [`core.json_schema`](#1-corejson_schema): JSON Schema Draft 7 subset
   validator
2. [`core.reflection`](#2-corereflection): `procedure-arity`, `type-name`,
   `describe`
3. [Time API (codegen builtins)](#3-time-api-codegen-builtins): ISO 8601
   format/parse, monotonic clocks, timezone offset
4. [`lib/agent/regex.esk`](#4-libagentregexesk): PCRE2 regex with capture
   groups
5. [`core.cache`](#5-corecache): LRU cache + `memoize` family
6. [PRNG: `make-prng` / `prng-random` (codegen builtins) + `lib/random/random.esk`](#6-prng-make-prng--prng-random-codegen-builtins--librandomrandomesk):
   seedable, per-stream PRNG isolation
7. [`core.streams`](#7-corestreams): SRFI 41 lazy streams
8. [`core.argparse`](#8-coreargparse): CLI argument parser
9. [`core.url`](#9-coreurl): RFC 3986 percent-encoding + `url-parse`
   (system builtin)
10. [`core.data.base64` — base64url variants](#10-coredatabase64--base64url-variants)
11. [`call-with-values` finalisation (codegen builtin)](#11-call-with-values-finalisation-codegen-builtin)
12. [Cross-references and module loading](#12-cross-references-and-module-loading)

---

## Mapping from the CHANGELOG headline to the on-disk implementation

The v1.2.0-scale release note reads:

> finalises the v1.2 stdlib (json_schema, reflection, time API, regex
> capture groups, memoization, PRNG seeding, lazy streams)

The actual layout is:

| CHANGELOG label              | Implementing file(s)                                                              | Module require line                                |
|------------------------------|-----------------------------------------------------------------------------------|----------------------------------------------------|
| `core.json_schema` validator | [`lib/core/json_schema.esk`](../lib/core/json_schema.esk)                         | `(require core.json_schema)` (auto via `stdlib`)   |
| Reflection                   | [`lib/core/reflection.esk`](../lib/core/reflection.esk) + codegen `procedure-arity`| `(require core.reflection)` (auto via `stdlib`)    |
| Time API                     | [`lib/core/system_builtins.c`](../lib/core/system_builtins.c) (no `.esk` wrapper) | none — names are codegen builtins                  |
| Regex capture groups         | [`lib/agent/regex.esk`](../lib/agent/regex.esk) + `lib/agent/c/agent_regex.c`     | `(load "lib/agent/regex.esk")` (force-loaded in JIT)|
| Memoization / cache          | [`lib/core/cache.esk`](../lib/core/cache.esk)                                     | `(require core.cache)` — **NOT** auto-loaded       |
| PRNG seeding                 | [`lib/core/prng.cpp`](../lib/core/prng.cpp) + `lib/random/random.esk`             | codegen builtins; `(require random.random)` for high-level wrappers |
| Lazy streams                 | [`lib/core/streams.esk`](../lib/core/streams.esk)                                 | `(require core.streams)` (auto via `stdlib`)       |
| Argparse                     | [`lib/core/argparse.esk`](../lib/core/argparse.esk)                               | `(require core.argparse)` — **NOT** auto-loaded    |
| URL                          | [`lib/core/url.esk`](../lib/core/url.esk) + system builtin `url-parse`            | `(require core.url)` (auto via `stdlib`)           |
| base64 / base64url           | [`lib/core/data/base64.esk`](../lib/core/data/base64.esk) + `core.url` re-exports | `(require core.data.base64)` / `(require core.url)`|
| `call-with-values`           | codegen builtin (`ESHKOL_CALL_WITH_VALUES_OP` in `parser.cpp` and `llvm_codegen.cpp`) | none — special form                                |

Modules from the brief that have *no separate file* in `lib/core/`:

- **Time API** is **not** a `core.time` module — it ships as codegen builtins
  registered in [`lib/core/system_builtins.c`](../lib/core/system_builtins.c)
  with the C trampolines around lines 313-561 and the LLVM dispatch around
  line 12124 of `lib/backend/llvm_codegen.cpp`. Documented in section 3.
- **`core.regex`** is **not** in `lib/core/`. The capture-group-capable regex
  wrapper lives at [`lib/agent/regex.esk`](../lib/agent/regex.esk) wrapping
  `lib/agent/c/agent_regex.c` (PCRE2). Documented in section 4.
- **`core.random`** is **not** in `lib/core/`. The high-level RNG wrappers
  live at [`lib/random/random.esk`](../lib/random/random.esk); the
  per-stream isolation primitives (`make-prng`, `prng-random`,
  `prng-random-integer`, `prng?`) are codegen builtins backed by
  [`lib/core/prng.cpp`](../lib/core/prng.cpp). Documented in section 6.
- **`core.control` (`call-with-values` finalisation)**: There *is* a `lib/core/control/trampoline.esk`, but `call-with-values` itself is not in it. It is a parser-recognised special form with codegen in `llvm_codegen.cpp`. The v1.2 work was the named-consumer resolution fix listed in `CHANGELOG.md:758`. Documented in section 11.

---

## 1. `core.json_schema`

**Source**: [`lib/core/json_schema.esk`](../lib/core/json_schema.esk).
**Auto-loaded**: yes, via `(require stdlib)`.
**Direct import**: `(require core.json_schema)`.

A Draft-7-subset JSON Schema validator that operates on the output of
`(json-parse …)`. The schema document is itself a parsed-JSON value
(`hash-table` for objects, list for arrays, etc.). The grammar of supported
keywords is documented at the head of the source file (lines 6-23).

### Provided symbols

```scheme
(provide json-schema-valid? json-schema-validate)
```

(Source: `lib/core/json_schema.esk:39`. Only two symbols are exported —
predicate and error-list variant.)

### Supported keywords (verbatim from source lines 6-23)

| Keyword                | Applies to                | Notes                                                                          |
|------------------------|---------------------------|--------------------------------------------------------------------------------|
| `type`                 | any                       | string or list of strings                                                      |
| `properties`           | object                    | `{name → subschema}`                                                           |
| `required`             | object                    | list of property name strings                                                  |
| `additionalProperties` | object                    | `#f` rejects extras; default is allowed                                        |
| `items`                | array                     | subschema applied to every element                                             |
| `minItems` / `maxItems`| array                     | integer bound                                                                  |
| `minLength` / `maxLength` | string                 | integer bound on `string-length`                                               |
| `minimum` / `maximum`  | number / integer          | inclusive bound                                                                |
| `exclusiveMinimum` / `exclusiveMaximum` | number / integer | strict bound                                                                |
| `enum`                 | any                       | `equal?` match against any element                                             |
| `const`                | any                       | `equal?` match                                                                 |
| `pattern`              | string                    | **substring containment** only — no full regex (deliberately so `core.json_schema` does not depend on PCRE2) |
| `oneOf`                | any                       | exactly one subschema must validate                                            |
| `anyOf`                | any                       | at least one must validate                                                     |
| `allOf`                | any                       | every subschema must validate                                                  |
| `not`                  | any                       | subschema must NOT validate                                                    |

A schema of `#t` accepts every value. A schema of `#f` rejects every value (`json_schema.esk`). Both cases were added per Draft 6/7 boolean shorthand.

### `(json-schema-valid? schema value)` → boolean

Predicate form. Returns `#t` iff `value` validates against `schema`. Implemented
in terms of `json-schema-validate` (line 364-365):

```scheme
(define (json-schema-valid? schema value)
  (null? (json-schema-validate schema value)))
```

**Edge cases**:

- A non-`hash-table` schema (other than `#t`/`#f`) passes through as valid
  (`json_schema.esk`). This is deliberate so that callers can pass `'()`
  for "no constraint".
- An empty array (`'()`) is treated as type `"array"` by `jsv-matches-type?`
  (line 65, 86) — i.e. `(json-schema-valid? '#hash(("type" . "array")) '())`
  is `#t`.

### `(json-schema-validate schema value)` → list of strings

Returns the full error list. Each error string carries a JSON-pointer-style
path joined by `/` (`json_schema.esk`):

```
"/users/0/age: expected integer, got string"
```

Empty list means valid. The path begins empty at the root and is extended via
`path-extend` at each property or array index.

**Edge cases**:

- The implementation distinguishes `hash-table` and `list` value types so a
  string is never misclassified as an array even though `(list? x)` is
  permissive on heap pointers (`json_schema.esk`, fix logged in
  `CHANGELOG.md:377-382`).
- `validate-array-items` walks the cons chain recursively (line 298). For a long list (>~10⁴ elements) this is `O(n)` stack frames, and the validator does not use a trampoline.

### Worked example: a user-record schema

```scheme
(require stdlib)                               ; auto-loads core.json_schema

(define user-schema
  (json-parse
    "{\"type\": \"object\",
      \"properties\": {
        \"name\":  {\"type\": \"string\", \"minLength\": 1},
        \"age\":   {\"type\": \"integer\", \"minimum\": 0, \"maximum\": 120},
        \"email\": {\"type\": \"string\", \"pattern\": \"@\"}
      },
      \"required\": [\"name\", \"email\"]}"))

(define alice (json-parse "{\"name\":\"alice\",\"email\":\"a@x.io\",\"age\":30}"))
(define malformed (json-parse "{\"name\":\"alice\",\"email\":\"no-at-sign\"}"))

(display (json-schema-valid?    user-schema alice))      (newline)   ; #t
(display (json-schema-validate  user-schema malformed))  (newline)
;; → ("/email: string does not contain pattern \"@\"")
```

Round-trip path-bearing error reporting is exercised by
`tests/v1_2_edge_cases/json_schema_test.esk:195-201`, which checks both that
exactly one error is returned and that the error string contains both the JSON
pointer `/users/0/score` and the keyword `minimum`.

### Cross-references

- Object construction: see `(json-parse …)`, `(make-hash-table)` and
  `(hash-table-ref …)` in the main API reference.
- For pattern matching beyond substring containment, compile a PCRE2 regex with [`regex-compile`](#4-libagentregexesk) and check separately. The JSON Schema validator deliberately does not pull in `agent/regex.esk` to keep its dependency footprint to `core.list.*`, `core.strings`, and `core.json` (`json_schema.esk`).

---

## 2. `core.reflection`

**Source**: [`lib/core/reflection.esk`](../lib/core/reflection.esk).
**Auto-loaded**: yes, via `(require stdlib)`.
**Direct import**: `(require core.reflection)`.

Runtime reflection primitives. The module exposes two Scheme-level helpers. A third primitive, `(procedure-arity proc)`, is a *codegen* builtin implemented in `lib/backend/llvm_codegen.cpp` and not redefined here.

### Provided symbols

```scheme
(provide describe)
```

`type-name` and `procedure-arity` are builtins (native codegen and bytecode VM) documented alongside, since they are part of the same reflection surface. `describe` uses `procedure-arity`.

### `(type-name value)` → symbol

Returns the value's type as a symbol from the runtime's one type-name
vocabulary (`lib/core/value_type_names.h`), the same on JIT, AOT and the
bytecode VM: `'integer` (fixnums and bignums), `'rational`, `'real`,
`'complex`, `'boolean`, `'char`, `'string`, `'symbol`, `'pair`, `'null`,
`'vector`, `'tensor`, `'bytevector`, `'hash-table`, `'procedure` (closures and
builtins alike), `'continuation`, `'port`, `'promise`, `'parameter`,
`'exception`, `'unspecified`, and the domain types (`'dual-number`,
`'logic-var`, `'fact`, `'knowledge-base`, `'factor-graph`, `'workspace`, ...).
A value outside the vocabulary answers `'unknown`. The REPL's machine-mode
`value_type` field uses the same names.

```scheme
(type-name 42)              ; → 'integer
(type-name 3.14)            ; → 'real
(type-name "hello")         ; → 'string
(type-name 'foo)            ; → 'symbol
(type-name #t)              ; → 'boolean
(type-name '())             ; → 'null
(type-name (list 1 2))      ; → 'pair
(type-name (vector 1 2 3))  ; → 'vector
(type-name (lambda (x) x))  ; → 'procedure
(type-name 1/3)             ; → 'rational
(type-name (expt 2 100))    ; → 'integer
(type-name (make-hash-table)) ; → 'hash-table
```

### `(describe value)` → string

Returns a one-line human-readable description (source 62-91). The output format
is fixed (regression-tested by
`tests/v1_2_edge_cases/reflection_describe_test.esk`):

| Value class | Output template                           | Example                            |
|-------------|-------------------------------------------|------------------------------------|
| `null`      | `"null"`                                  | `(describe '()) ⇒ "null"`          |
| boolean     | `"boolean: #t"` / `"boolean: #f"`          | `(describe #t) ⇒ "boolean: #t"`    |
| integer     | `"integer: <n>"`                           | `(describe 42) ⇒ "integer: 42"`    |
| real        | `"real: <n>"`                              | `(describe 3.14) ⇒ "real: 3.14"`   |
| string      | `"string[<n>]: \"<s>\""`                   | `(describe "hi") ⇒ "string[2]: \"hi\""` |
| symbol      | `"symbol: <name>"`                         | `(describe 'foo) ⇒ "symbol: foo"`  |
| char        | `"char: #\\<c>"`                           | `(describe #\a) ⇒ "char: #\\a"`    |
| pair        | `"pair (length <n>)"`                      | `(describe (list 1 2 3)) ⇒ "pair (length 3)"` |
| vector      | `"vector[<n>]"`                            | `(describe (vector 1 2)) ⇒ "vector[2]"` |
| procedure   | `"procedure: arity=<n>"`                   | `(describe car) ⇒ "procedure: arity=1"` |
| anything else | `"unknown"`                              |                                    |

**Edge cases**:

- For lists, `(length value)` is invoked. On a circular list this loops forever. `describe` is *not* safe to call on shared mutable cons cycles.
- For procedures, `procedure-arity` returns the *fixed* parameter count.
  Variadic procedures count only parameters before the rest argument, so
  `(lambda rest ...)` returns `0` while `(lambda (head . rest) ...)` returns
  `1`.

### `(procedure-arity proc)` → integer

Codegen builtin (`lib/backend/llvm_codegen.cpp`). Returns the fixed parameter
count of any procedure value: top-level definitions, named lambdas, inline
lambdas, stdlib builtins, imported functions, and aliases all answer
correctly. Variadic procedures return the number of *fixed* parameters before
the rest argument (the variadic `. rest` portion is not counted).

```scheme
(define (zero) 42)
(define (one x) x)
(define (two a b) (+ a b))
(define (variadic . rest) (length rest))
(define (leading-variadic head . rest) (+ head (length rest)))
(define imported-fold-left fold-left)

(procedure-arity zero)                    ; → 0
(procedure-arity one)                     ; → 1
(procedure-arity two)                     ; → 2
(procedure-arity variadic)                ; → 0
(procedure-arity leading-variadic)        ; → 1
(procedure-arity (lambda (a b c) a))      ; → 3
(procedure-arity car)                     ; → 1
(procedure-arity fold-left)               ; → 3
(procedure-arity imported-fold-left)      ; → 3
```

### `record-fields` — deferred

The CHANGELOG and the reflection.esk header (`lib/core/reflection.esk:10-15`, 93-109) both note `record-fields` as deferred. The current `define-record-type` expansion stores the record's *type tag* in slot 0 of the underlying vector. The field names exist only at parser-expansion time. A value-level reflection like `(record-fields some-record)` requires a runtime registry that has not yet been built. The file documents the implementation plan inline (~1 day of parser + small runtime helper work).

### Worked example: a generic logger

```scheme
(require stdlib)

(define (log-arg name value)
  (display name) (display " = ") (display (describe value)) (newline))

(define (process input)
  (log-arg "input" input)
  (cond
    ((eq? (type-name input) 'pair)    (apply + input))
    ((eq? (type-name input) 'vector)  (vector-ref input 0))
    ((eq? (type-name input) 'integer) (* input 2))
    (else
      (display "unsupported type: ") (display (type-name input)) (newline)
      #f)))

(process 21)               ; input = integer: 21    →  42
(process (list 1 2 3))     ; input = pair (length 3) →  6
(process (vector 'a 'b))   ; input = vector[2]      →  'a
```

### Cross-references

- `procedure-arity` is also the foundation for `core.functional.curry` (which
  reads arity to decide when to apply).
- `describe` underpins the debugger's "show me a value" feature in the REPL
  prompt.

---

## 3. Time API (codegen builtins)

**Source**: [`lib/core/system_builtins.c`](../lib/core/system_builtins.c) (lines 313-561 for the time block) and the LLVM dispatch in `lib/backend/llvm_codegen.cpp` (lines 12004-12131, return-type metadata at lines 1174-1183). **Module require line**: none. Every name below is a codegen builtin and is available without `(require …)`. The `vm_prelude_cache.h` exports them to the standalone VM as well.

There is **no** `core.time` module. The brief listed one, but what actually ships is a flat set of nine codegen-builtin time primitives. These are listed in roughly the order they appear in `system_builtins.c`.

### Conventions

- All "epoch" times use the Unix epoch (1970-01-01T00:00:00 UTC).
- `format-iso8601` / `parse-iso8601` work in **nanoseconds since epoch**
  (`int64`), not milliseconds and not seconds. This is the granularity exposed
  by `current-time-ns`.
- `current-timestamp` returns **seconds since epoch as a `double`** (so it
  carries sub-second precision but is easier to compare against POSIX
  timestamps).
- `monotonic-time-ms` is monotonic and not adjusted by NTP / wall-clock
  changes; use it for elapsed-time measurement, never for absolute timestamps.

### `(current-time-ns)` → integer

Wall-clock nanoseconds since the Unix epoch. Codegen returns an `int64` tagged
value (`function_return_types["current-time-ns"] = BuiltinTypes::Integer`).

### `(current-timestamp)` → real

Wall-clock seconds since the Unix epoch as a `double`. The C implementation
uses `clock_gettime(CLOCK_REALTIME)` on POSIX and `GetSystemTimeAsFileTime` on
Windows (`system_builtins.c`).

```scheme
(define t (current-timestamp))
(display t) (newline)
;; → 1747700000.123456  (Wed May 20 …)
```

### `(format-iso8601 ns)` → string

Formats an `int64` nanosecond timestamp as
`"YYYY-MM-DDTHH:MM:SS.mmmZ"` (always UTC, always millisecond precision,
always `Z` suffix). Source: `system_builtins.c`.

```scheme
(format-iso8601 0)                          ; → "1970-01-01T00:00:00.000Z"
(format-iso8601 1000000000)                 ; → "1970-01-01T00:00:01.000Z"
(format-iso8601 1704067200789000000)        ; → "2024-01-01T00:00:00.789Z"
```

**Edge cases**:

- Accepts both `int64`-tagged and `double`-tagged input. If the input is a
  double (e.g. `(format-iso8601 1.7e18)`) the implementation casts back to
  `int64` (`system_builtins.c`).
- Negative ns values are accepted and represent pre-epoch dates. The formatter uses `gmtime_r` and is bounded by what `time_t` can hold on the host.

### `(parse-iso8601 str)` → integer or `#f`

Parses `"YYYY-MM-DDTHH:MM:SS[.fff][Z|±HH:MM]"` to `int64` nanoseconds since epoch. Returns `#f` on any malformed input, so callers can disambiguate "this string is garbage" from "this string represents epoch zero" (which is the `int64` value `0`).

Accepted forms (`system_builtins.c`):

- `2024-01-01T00:00:00Z`: base form, UTC
- `2024-01-01 00:00:00Z`: space accepted as the `T` separator
- `2024-01-01T00:00:00.500Z`: fractional seconds, up to 9 digits, internally truncated/padded to milliseconds
- `2024-01-01T05:00:00+05:00`: positive offset (subtracted to reach UTC)
- `2024-01-01T12:00:00-05:00`: negative offset (added to reach UTC)
- `1970-01-01T00:00:00Z`: epoch zero parses to `0`

Rejected (returns `#f`):

- `"not-a-date"`, `"2024"`, `"2024-01-01"` (date-only — time portion required),
  and any string with trailing junk after the timezone marker.

### `(format-relative seconds-ago)` → string

Renders a non-negative `int64` of seconds into a coarse human-readable string.
Source: `system_builtins.c`.

| `seconds-ago` range | Output template      | Example                                 |
|---------------------|----------------------|-----------------------------------------|
| `[0, 60)`           | `"<n>s ago"`         | `(format-relative 30) ⇒ "30s ago"`      |
| `[60, 3600)`        | `"<n>m ago"`         | `(format-relative 600) ⇒ "10m ago"`     |
| `[3600, 86400)`     | `"<n>h ago"`         | `(format-relative 3600) ⇒ "1h ago"`     |
| `[86400, ∞)`        | `"<n>d ago"`         | `(format-relative 172800) ⇒ "2d ago"`   |

Negative input is clamped to `0` (line 454).

### `(local-timezone-offset)` → integer

Returns the local timezone offset in seconds east of UTC. Implementation uses
`localtime_r(now)` and `gmtime_r(now)` followed by `difftime(mktime(local), mktime(utc))`
(`system_builtins.c`).

On the WebAssembly build (`ESHKOL_VM_WASM`) this returns `0` unconditionally
since the browser sandbox does not expose a deterministic timezone API.

### `(monotonic-time-ms)` → integer

Monotonic milliseconds since some unspecified origin. Use it only for *elapsed-time* measurements. On Linux/macOS it uses `clock_gettime(CLOCK_MONOTONIC)`. On Windows it uses `GetTickCount64`. (`system_builtins.c`.)

### High-precision timing helpers (in `lib/stdlib.esk`)

`lib/stdlib.esk` defines three additional helpers on top of `current-time-ns`
(lines 96-113):

```scheme
(define (current-time-us)
  "Current Unix time in microseconds"
  (/ (current-time-ns) 1000.0))

(define (time-ns thunk)
  "Execute thunk and return elapsed time in nanoseconds"
  (let ((start (current-time-ns)))
    (thunk)
    (- (current-time-ns) start)))

(define (time-us thunk)
  "Execute thunk and return elapsed time in microseconds"
  (/ (time-ns thunk) 1000.0))

(define (time-it thunk iterations)
  "Execute thunk N times, return average time in nanoseconds"
  (let ((start (current-time-ns)))
    (let loop ((i 0))
      (when (< i iterations)
        (thunk)
        (loop (+ i 1))))
    (/ (- (current-time-ns) start) iterations)))
```

Use `time-ns` / `time-us` for one-shot measurement and `time-it` for averaged
microbenchmarks. Note that these wrap `current-time-ns` (wall-clock), not
`monotonic-time-ms`; the choice is deliberate because nanosecond-resolution
monotonic clocks vary widely across platforms, whereas `current-time-ns` is
universally implemented to nanosecond precision.

### Worked example: round-trip an ISO 8601 timestamp

```scheme
(let* ((s0 "2026-04-17T12:34:56.789Z")
       (ns (parse-iso8601 s0))
       (s1 (format-iso8601 ns)))
  (display (string=? s0 s1)) (newline))         ; → #t
```

(Source: regression-tested by `tests/v1_2_edge_cases/time_api_test.esk:50-55`.)

### Worked example: bench a function with `time-ns`

```scheme
(require stdlib)

(define (slow-sum n)
  (let loop ((i 0) (acc 0))
    (if (>= i n) acc
        (loop (+ i 1) (+ acc i)))))

(define elapsed (time-ns (lambda () (slow-sum 100000))))
(display "took ") (display elapsed) (display " ns") (newline)
```

### Cross-references

- For Wall-clock monotonicity guarantees, contrast `current-time-ns` (NTP-
  adjustable) with `monotonic-time-ms` (immune to clock jumps).
- For ISO 8601 strings produced or consumed by JSON, use `format-iso8601` /
  `parse-iso8601` directly — the JSON parser preserves them as plain strings.

---

## 4. `lib/agent/regex.esk`

**Source**: [`lib/agent/regex.esk`](../lib/agent/regex.esk) wraps [`lib/agent/c/agent_regex.c`](../lib/agent/c/agent_regex.c) (PCRE2). **Module require line**: none — this is not a `(require …)` module. The agent FFI archive is force-loaded into `eshkol-run`, and the JIT picks up `eshkol_regex_*` C symbols via `dlsym(RTLD_DEFAULT)`. Code that needs the helpers explicitly can use `(load "lib/agent/regex.esk")` or rely on the force-load side effect of `(require stdlib)`.

### Provided symbols

```scheme
(provide regex-compile regex-match regex-match? regex-match-all
         regex-replace regex-free
         regex-match-groups regex-group regex-named-group-number
         REGEX_CASELESS REGEX_MULTILINE REGEX_DOTALL)
```

(Source: `lib/agent/regex.esk:5-8`. The capture-group functions (`regex-match-groups`, `regex-group`, `regex-named-group-number`) are the v1.2 additions. The earlier surface only supported match-or-no-match.)

### Flag constants

```scheme
(define REGEX_CASELESS  1)
(define REGEX_MULTILINE 2)
(define REGEX_DOTALL    4)
```

Bitwise-OR them and pass the result to `regex-compile`'s optional second
argument. They map to PCRE2's `PCRE2_CASELESS`, `PCRE2_MULTILINE`,
`PCRE2_DOTALL` (`agent_regex.c`). The compile call always sets
`PCRE2_UTF`.

### `(regex-compile pattern [flags])` → integer handle or `-1`

Compiles a PCRE2 pattern. Returns a small positive integer handle (1 ≤ h < 256, taken from a fixed-size handle pool in `agent_regex.c`) or `-1` on compile failure. The pool is process-global. Do not leak handles or you will run out. Call `(regex-free h)` when done.

```scheme
(define digits  (regex-compile "[0-9]+"))
(define ci-word (regex-compile "[a-z]+" REGEX_CASELESS))
```

### `(regex-match handle subject)` → string or `#f`

Returns the first matching substring or `#f` if no match. The internal buffer is `4096` bytes. Matches longer than that are truncated at the first NUL (`regex.esk`).

### `(regex-match? handle subject)` → boolean

Cheap predicate form. Passes `#f` for the match buffer so no string allocation
occurs (`regex.esk`).

### `(regex-match-all handle subject [max])` → list of strings

Returns up to `max` (default 100) non-overlapping matches. The underlying buffer is sized `max * 256` bytes. Matches share the buffer and are split on embedded NULs. Returns `'()` on no matches (`regex.esk`).

### `(regex-replace handle subject replacement)` → string

Performs PCRE2 substitution, replacing all non-overlapping matches. The buffer is sized `2 * (|subject| + |replacement|)`. On replace failure (negative return code) returns the original `subject` unchanged (`regex.esk`).

### `(regex-free handle)` → none

Releases the PCRE2 handle and returns it to the pool. After `regex-free`, the handle is invalid. Later use of it returns `0` from `regex-match-raw` and therefore `#f` from `regex-match?` / `regex-match`.

### Capture groups (v1.2 addition)

#### `(regex-match-groups handle subject)` → list of strings or `#f`

Matches `subject` and returns `(list full-match group1 group2 …)` on a match, `#f` on no match. `group 0` is the full match, and `group 1..N` are the captured subgroups in left-to-right declaration order. An unset optional group (e.g. the `b` in `a(b)?c` when `b` is absent) is returned as the empty string `""` (`regex.esk`).

#### `(regex-group match-groups idx)` → string or `#f`

Accessor by integer index into the list returned by `regex-match-groups`.
Index `0` is the full match. Out-of-range indices return `#f`
(`regex.esk`).

#### `(regex-named-group-number handle name)` → integer

Returns the integer index of a PCRE2 named capture group `(?<name>...)`, or
`-1` if no such name exists in the compiled pattern (`regex.esk`).
Combine with `regex-group` to do "give me the group called 'year'":

```scheme
(define h (regex-compile "(?<year>[0-9]{4})-(?<mon>[0-9]{2})-(?<day>[0-9]{2})"))
(define m (regex-match-groups h "2026-05-20"))
(define year-idx (regex-named-group-number h "year"))
(display (regex-group m year-idx))  ; → "2026"
(regex-free h)
```

### ReDoS protection

`agent_regex.c` installs a process-global `pcre2_match_context` with
a match-limit of 10 million backtrack steps and a depth-limit of 100 000.
Pathological patterns like `(a+)+$` against a long subject of `a`s with one
trailing non-`a` will return *no match* rather than hang the calling thread.
The limit is conservatively chosen — legitimate matches finish in tens of
milliseconds even on the largest realistic inputs.

### Worked example: extract structured fields from a log line

```scheme
(define re
  (regex-compile "(?<lvl>INFO|WARN|ERROR) \\[(?<ts>[^\\]]+)\\] (?<msg>.*)"))

(define line "INFO [2026-05-20T12:34:56Z] starting compile")

(define m (regex-match-groups re line))
(when m
  (display "level: ") (display (regex-group m (regex-named-group-number re "lvl"))) (newline)
  (display "ts:    ") (display (regex-group m (regex-named-group-number re "ts")))  (newline)
  (display "msg:   ") (display (regex-group m (regex-named-group-number re "msg"))) (newline))

(regex-free re)
```

### Cross-references

- For percent-encoded URLs, use [`url-decode`](#9-coreurl) before applying a
  regex.
- The standalone VM exposes a different regex surface (`tests/vm/regex_surface_regression.esk`) that returns an alist instead of a list. This document covers the LLVM/JIT/AOT path. The VM-side surface differs in shape, with an alist versus a list. Cross-check `tests/vm/regex_surface_regression.esk` before porting code between targets.

---

## 5. `core.cache`

**Source**: [`lib/core/cache.esk`](../lib/core/cache.esk). **Direct import**: `(require core.cache)`. **Not auto-loaded** by `(require stdlib)` (`lib/stdlib.esk` deliberately omits it; see the comment at `lib/stdlib.esk:64-69` regarding `core.testing`; the same approach is taken for `core.cache` to keep the auto-load surface tight).

The implementation consists of a bounded LRU cache and a memoiser built on top of it. The cache is a simple hash-table-plus-timestamp scheme described at the head of the source file (lines 16-23). Eviction walks the table to find the lowest timestamp, an `O(n)` operation that trades implementation simplicity for strictly-bounded memory. This design is appropriate for hundreds-to-low-thousands of entries, which covers the typical agent-workflow cache.

### Provided symbols

```scheme
(provide make-lru-cache lru-get lru-get/default lru-set! lru-has?
         lru-delete! lru-size lru-capacity lru-clear!
         memoize memoize/cap
         memoize1 memoize1/cap memoize2 memoize2/cap)
```

(Source: `lib/core/cache.esk:29-32`.)

### Internal representation

Each cache handle is a 3-element vector `#(capacity counter-box ht)`
(`cache.esk`):

- `capacity`: the configured max entry count.
- `counter-box`: a single-cell `(list n)` used as a mutable monotonic timestamp.
- `ht`: a hash table mapping keys to `(cons value timestamp)`.

This representation matters for users who want to introspect a cache. Do not rely on it beyond what the public API gives you. It explains why `hash-table-keys` does not return cache keys directly (you would need `(hash-table-keys (vector-ref cache 2))`, which is unsupported).

### `(make-lru-cache capacity)` → cache handle

Constructs an LRU cache with the given positive-integer capacity.

**Edge case**: passing `0`, a negative number, or a non-integer raises an
error via `(error …)` — exercised by
`tests/v1_2_edge_cases/cache_test.esk:107-110` (`check-raises`).

### `(lru-capacity cache)` → integer

The configured maximum, unchanged from `make-lru-cache`.

### `(lru-size cache)` → integer

Current number of entries (≤ `lru-capacity`).

### `(lru-has? cache key)` → boolean

Membership test without touching the timestamp.

### `(lru-get cache key)` → value or `#f`

Returns the cached value and bumps its timestamp on a hit. On a miss it returns `#f`, which means a cache that legitimately stores `#f` is ambiguous. Use `lru-get/default` if your value space includes `#f`.

### `(lru-get/default cache key default)` → value or `default`

Like `lru-get` but returns `default` on a miss. Still bumps the timestamp on
a hit (`cache.esk`).

### `(lru-set! cache key value)` → unspecified

Stores `value` under `key`. If `key` already exists, updates the value and
touches the timestamp (does not change `lru-size`). Otherwise inserts, and if
this would exceed `capacity`, evicts the lowest-timestamp entry first
(`cache.esk`).

### `(lru-delete! cache key)` → boolean

Removes `key` from the cache. Returns `#t` if the key was present, `#f`
otherwise.

### `(lru-clear! cache)` → unspecified

Drops every entry (`cache.esk`).

### `memoize` family

`memoize`-class functions wrap a deterministic function so identical arguments
return the cached prior result. The cache is per-wrapped-function: each
invocation of `memoize` allocates a fresh `make-lru-cache`.

#### `(memoize1 fn)` → 1-ary function

Memoise a 1-argument function with default capacity 1024.

#### `(memoize1/cap fn capacity)` → 1-ary function

Memoise a 1-argument function with the given capacity.

#### `(memoize2 fn)` → 2-ary function

Memoise a 2-argument function. The cache key is the string concatenation of
`(display x port)` and `(display y port)` separated by NUL (`cache.esk`),
so structural-equality (`equal?`-style) matching is achieved without
allocating a fresh cons cell per call.

#### `(memoize2/cap fn capacity)` → 2-ary function

`memoize2` with custom capacity.

#### `(memoize fn)` and `(memoize/cap fn capacity)`

Aliases for `memoize1` and `memoize1/cap` respectively. Use them when the
arity is implicit.

**Why only 1- and 2-ary memoisation?** Variadic
`(lambda args …)` capturing free variables interacts badly with the closure-
ABI codepath in compile-to-binary mode (see the explanatory comment in
`cache.esk`). Callers needing N-ary memoisation should pre-curry
their arguments into a single list and memoise the 1-ary wrapper.

### Worked example: memoised Fibonacci with LRU eviction

```scheme
(require core.cache)

(define call-count 0)
(define (slow-square x)
  (set! call-count (+ call-count 1))
  (* x x))

(define square (memoize1 slow-square))

(display (square 5)) (newline)   ; 25, slow-square ran
(display (square 5)) (newline)   ; 25, cache hit (call-count unchanged)
(display (square 6)) (newline)   ; 36, new entry
(display call-count) (newline)   ; → 2 (not 3)
```

### Worked example: LRU eviction order

```scheme
(require core.cache)

(define c (make-lru-cache 3))
(lru-set! c 'a 1)
(lru-set! c 'b 2)
(lru-set! c 'c 3)
(lru-get c 'a)         ; touch 'a — 'b is now coldest
(lru-get c 'c)         ; touch 'c
(lru-set! c 'd 4)      ; capacity hit — evicts 'b (the only un-touched key)

(display (lru-has? c 'a)) (newline)   ; #t
(display (lru-has? c 'b)) (newline)   ; #f — evicted
(display (lru-has? c 'c)) (newline)   ; #t
(display (lru-has? c 'd)) (newline)   ; #t
```

(Source: regression-tested by `tests/v1_2_edge_cases/cache_test.esk:36-49`.)

### Cross-references

- For a *recursive* memoisation that survives across calls, use a module-level `memoize1`-wrapped function rather than re-wrapping inside the function body. Re-wrapping creates a fresh cache per call and defeats the purpose.
- For very large caches (>10⁶ entries) the `O(n)` eviction scan becomes measurable. The source-level comment recommends an external store at that scale (`cache.esk`).

---

## 6. PRNG: `make-prng` / `prng-random` (codegen builtins) + `lib/random/random.esk`

**Sources**:

- [`lib/core/prng.cpp`](../lib/core/prng.cpp): C runtime backing the
  per-stream isolated PRNG state.
- `lib/backend/llvm_codegen.cpp`: codegen dispatch.
- `lib/backend/llvm_codegen.cpp`: the inline documentation block
  describing the API and the registration pattern.
- [`lib/random/random.esk`](../lib/random/random.esk): high-level
  distribution sampling built on top of the global `(random)` function.

**Module require lines**:

- Per-stream isolation primitives (`make-prng`, `prng-random`,
  `prng-random-integer`, `prng?`, `set-random-seed!`): **none** — they are
  codegen builtins, available everywhere.
- High-level distribution wrappers: `(require random.random)` or
  `(require "random")` (path-based fallback).

There is **no** `core.random` module. The brief listed one, but the actual implementation has two halves: codegen builtins for the seed/isolation mechanics, and a `.esk` library for the distribution-sampling helpers.

### Global PRNG (drand48-compatible)

The codegen for `(random)` calls libc's `drand48`. On Linux/macOS this is the system implementation. On Windows it routes through the `eshkol`-shipped shim in `platform_runtime.cpp` (`prng.cpp`).

#### `(set-random-seed! seed)` → unspecified

Seed the global PRNG with the low 32 bits of the integer argument. Repeating
the seed replays the same sequence. On the first draw without an explicit
seed, the runtime initialises the 48-bit state from operating-system entropy.

#### `(random)` → real in `[0.0, 1.0)`

Standard drand48-style uniform sample. Mutex-protected on the global state.

### Per-stream isolated PRNG

For parallel workloads and paper-artefact reproducibility, the global PRNG's
shared mutex is a problem: two `parallel-map` workers calling `(random)`
interleave nondeterministically. The per-stream API gives each thread its
own state and removes the lock.

#### `(make-prng seed)` → PRNG handle

Allocates a fresh PRNG state on the arena, seeded as
`(seed << 16) | 0x330E` (matching POSIX `srand48`). The handle is a heap
pointer with header subtype `HEAP_SUBTYPE_PRNG`. The same seed produces the
same sequence as a freshly-seeded global PRNG (the documentation comment at
`prng.cpp` calls this out explicitly).

#### `(prng-random p)` → real in `[0.0, 1.0)`

Advance the given PRNG state and return the next double. Lock-free.

#### `(prng-random-integer p n)` → integer in `[0, n)`

Advance the given PRNG state and return the next integer in `[0, n)`. The implementation uses multiply-then-floor. Bias is `< 1/2^48`, well below user-visible (`prng.cpp`). Returns `0` if `n ≤ 0` or `p` is null.

#### `(prng? x)` → boolean

Heap-subtype check: returns `#t` iff `x` is a value allocated by `make-prng`.
Other heap pointers, integers, strings, and `#f` all answer `#f`.

### Worked example: deterministic parallel sampling

```scheme
(require stdlib)

;; Each worker gets its own PRNG seeded from a deterministic root —
;; two runs with the same root produce bit-identical samples.

(define (worker root-seed worker-id n)
  (let ((p (make-prng (+ root-seed worker-id))))
    (let loop ((i 0) (acc 0.0))
      (if (>= i n) acc
          (loop (+ i 1) (+ acc (prng-random p)))))))

(define s1 (worker 42 0 1000))
(define s2 (worker 42 0 1000))
(display (= s1 s2)) (newline)              ; → #t — bit-identical

(define s3 (worker 42 1 1000))
(display (= s1 s3)) (newline)              ; → #f — different stream
```

(Source: regression-tested by
`tests/v1_2_edge_cases/prng_seeding_test.esk:36-69`.)

### Distribution sampling — `lib/random/random.esk`

The high-level wrappers in `lib/random/random.esk` build on the global
`(random)`:

#### Provided symbols

```scheme
(provide random-float random-int random-bool random-choice
         qrandom qrandom-int qrandom-bool qrandom-choice
         uniform quniform normal-pair normal exponential poisson
         bernoulli geometric binomial
         random-tensor random-normal-tensor random-vector
         random-uniform-vector random-normal-vector
         shuffle sample weighted-choice
         set-random-seed! current-time-seed randomize!)
```

(Source: `lib/random/random.esk:9-16`.)

#### Highlights

| Function                          | Signature                            | Distribution                                          |
|-----------------------------------|--------------------------------------|-------------------------------------------------------|
| `(random-float)`                  | → real                               | uniform `[0, 1)` (alias for `(random)`)               |
| `(random-int low high)`           | int int → int                        | uniform integer in `[low, high]` (inclusive)          |
| `(random-bool)`                   | → boolean                            | 50/50                                                 |
| `(random-choice lst)`             | list → element                       | uniform pick                                          |
| `(uniform low high)`              | real real → real                     | uniform `[low, high]`                                 |
| `(normal mu sigma)`               | real real → real                     | Gaussian `N(μ, σ²)` (Box-Muller, one of two samples)  |
| `(normal-pair)`                   | → (list real real)                   | both Box-Muller samples (cheaper if you need two)     |
| `(exponential lambda)`            | real → real                          | exponential, rate λ                                   |
| `(poisson lambda)`                | real → int                           | Knuth small-λ algorithm                               |
| `(bernoulli p)`                   | real → 0 or 1                        | Bernoulli, returns int                                |
| `(geometric p)`                   | real → int                           | failures before first success                         |
| `(binomial n p)`                  | int real → int                       | trial method                                          |
| `(shuffle lst)`                   | list → list                          | Fisher-Yates                                          |
| `(sample lst k)`                  | list int → list                      | without replacement (via `shuffle` + take)            |
| `(weighted-choice items weights)` | list list → element                  | weights need not sum to 1                             |
| `(qrandom)`, `(qrandom-int hi)`,  `(qrandom-bool)`, `(quniform lo hi)` | various | quantum-random variants (hardware entropy when available) |

#### `set-random-seed!`, `current-time-seed`, `randomize!`

`set-random-seed!` is *also* the codegen builtin documented above. `lib/random/random.esk:236-238` wraps it for re-export under `(require random.random)`. `current-time-seed` returns `(time 0)`. `randomize!` is `(set-random-seed! (current-time-seed))`.

### Worked example: reproducible normal-distribution sampling

```scheme
(require random.random)

(set-random-seed! 12345)
(display (normal 0.0 1.0)) (newline)       ; deterministic, e.g. 0.318...
(display (normal 5.0 2.0)) (newline)

(set-random-seed! 12345)
(display (normal 0.0 1.0)) (newline)       ; same value as the first call
```

### Cross-references

- For `parallel-map` workloads where each worker needs its own randomness, use `make-prng` not the global `(random)`. The global form serialises on a mutex, while the per-stream form is lock-free (`prng.cpp`).
- For the consciousness-engine workspace's stochastic broadcasts, use
  `make-prng` to give each module its own reproducible stream.

---

## 7. `core.streams`

**Source**: [`lib/core/streams.esk`](../lib/core/streams.esk).
**Auto-loaded**: yes, via `(require stdlib)`.
**Direct import**: `(require core.streams)`.

A SRFI-41-style lazy stream library built on Eshkol's existing `delay` / `force` codegen primitives. Promises memoise: each tail is computed at most once even if `stream-cdr` is called repeatedly.

### Provided symbols

```scheme
(provide stream-null
         stream-null?
         stream-pair?
         stream?
         stream-cons
         stream-car
         stream-cdr
         stream-take
         stream-drop
         stream-ref
         stream-map
         stream-filter
         stream-for-each
         stream-zip
         stream-append
         stream-iterate
         stream-from
         stream-take-while
         stream-drop-while
         stream-length
         stream->list
         list->stream)
```

(Source: `lib/core/streams.esk:28-49`.)

### Important: no implicit delay

Eshkol has no `define-syntax`, so SRFI 41's macro form
`(stream-cons head tail-expr)` (which would implicitly delay `tail-expr`) is
unavailable. **Callers must wrap the tail with `delay` explicitly**
(`streams.esk`):

```scheme
(define (from n) (stream-cons n (delay (from (+ n 1)))))
(define ones (stream-cons 1 (delay ones)))                  ; cyclic
```

If you forget the `delay`, the tail evaluates strictly and an infinite stream
recurses forever.

### Construction and predicates

| Function                          | Returns                              | Notes                                                  |
|-----------------------------------|--------------------------------------|--------------------------------------------------------|
| `stream-null`                     | `'()`                                | The empty stream (a value, not a function)             |
| `(stream-null? s)`                | boolean                              | `(null? s)`                                            |
| `(stream-pair? s)`                | boolean                              | `(pair? s)`                                            |
| `(stream? s)`                     | boolean                              | true for `stream-null` or any pair                     |
| `(stream-cons head tail-promise)` | new stream cell                      | `(cons head tail-promise)`. Caller must `delay` the tail|
| `(stream-car s)`                  | head value                           |                                                        |
| `(stream-cdr s)`                  | next stream cell                     | Forces and memoises the tail promise                   |

### Indexing and slicing

| Function                | Signature                         | Behaviour                                                      |
|-------------------------|-----------------------------------|----------------------------------------------------------------|
| `(stream-take s n)`     | stream int → list                 | First `n` elements as a list; truncates at `stream-null`       |
| `(stream-drop s n)`     | stream int → stream               | Skip first `n` elements; idempotent at `stream-null`           |
| `(stream-ref s n)`      | stream int → element              | `n`-th element, 0-indexed                                      |
| `(stream-length s)`     | stream → int                      | **Loops forever** on an infinite stream                        |
| `(stream->list s)`      | stream → list                     | **Loops forever** on an infinite stream                        |
| `(list->stream lst)`    | list → stream                     | Lazy traversal of an eager list                                |

### Higher-order

| Function                    | Signature                                    | Behaviour                                                    |
|-----------------------------|----------------------------------------------|--------------------------------------------------------------|
| `(stream-map f s)`          | (a → b) stream-a → stream-b                  | Lazy                                                         |
| `(stream-filter pred s)`    | (a → bool) stream-a → stream-a               | Lazy                                                         |
| `(stream-for-each f s)`     | (a → unspecified) stream-a → '()             | Strict — walks until `stream-null`                           |
| `(stream-zip s1 s2)`        | stream stream → stream                       | Stops on the shorter; element is `(list h1 h2)`              |
| `(stream-append s1 s2)`     | stream stream → stream                       | Lazy concatenation                                           |
| `(stream-iterate f x)`      | (a → a) a → stream-a                         | Infinite `x, f(x), f(f(x)), …`                               |
| `(stream-from n)`           | int → stream-int                             | Infinite `n, n+1, n+2, …`                                    |
| `(stream-take-while pred s)`| (a → bool) stream-a → stream-a               | Stop at first `pred` failure                                 |
| `(stream-drop-while pred s)`| (a → bool) stream-a → stream-a               | Skip while `pred` is true                                    |

### Memoisation guarantee

`(stream-cdr s)` calls `(force (cdr s))`. Eshkol's `force` memoises by
construction, so repeated `stream-cdr` calls on the same cell do not re-run
the tail expression. The test
`tests/v1_2_edge_cases/streams_test.esk:76-91` exercises this: a counted
generator advances exactly once per fresh `stream-cdr`, and not at all on a
repeat.

### Worked example: sieve of Eratosthenes

```scheme
(require core.streams)

(define (sieve s)
  (let ((p (stream-car s)))
    (stream-cons p
      (delay (sieve (stream-filter
                      (lambda (n) (not (= 0 (remainder n p))))
                      (stream-cdr s)))))))

(define primes (sieve (stream-from 2)))

(display (stream-take primes 10)) (newline)
;; → (2 3 5 7 11 13 17 19 23 29)
```

### Worked example: cyclic stream

```scheme
(require core.streams)

(define zeros-and-ones
  (stream-cons 0 (delay (stream-cons 1 (delay zeros-and-ones)))))

(display (stream-take zeros-and-ones 6)) (newline)
;; → (0 1 0 1 0 1)
```

(Source: regression-tested by
`tests/v1_2_edge_cases/streams_test.esk:93-102`.)

### Worked example: filter-map pipeline on an infinite stream

```scheme
(require core.streams)

(define even-squares
  (stream-filter even?
    (stream-map (lambda (x) (* x x))
      (stream-from 1))))

(display (stream-take even-squares 5)) (newline)
;; → (4 16 36 64 100)
```

### Cross-references

- For an eager list-based equivalent, see `core.list.transform` and
  `core.list.higher_order`.
- Strict `stream->list` of an infinite stream loops forever; bound it with
  `(stream-take s n)` first if the stream might be infinite.

---

## 8. `core.argparse`

**Source**: [`lib/core/argparse.esk`](../lib/core/argparse.esk).
**Direct import**: `(require core.argparse)`. **Not auto-loaded** by
`(require stdlib)` — `argparse` is a leaf module that only programs which
actually parse `command-line` need.

### Provided symbols

```scheme
(provide parse-args arg-get arg-positional arg-has? argparse-help)
```

(Source: `lib/core/argparse.esk:36`.)

### Spec format

A spec is a list of four-element lists in the form `(name type default desc)`. This structure is purely positional because Eshkol's reader at v1.2 does not support `#:default`-style keyword arguments in list literals (`argparse.esk`).

```scheme
(define spec
  (list (list '--name    'string  "World" "Your name")
        (list '--count   'integer 1       "How many greetings")
        (list '--verbose 'boolean #f      "Verbose output")))
```

- `name`: symbol, must start with `--` (long-form only at v1.2)
- `type`: one of `'string 'integer 'number 'boolean`
- `default`: value used when the flag is absent from `argv`
- `desc`: string used by `argparse-help`

### Recognised flag forms

| Form                | Behaviour                                                                      |
|---------------------|--------------------------------------------------------------------------------|
| `--name value`      | Long flag with the next token as its value                                     |
| `--name=value`      | Long flag with inline value                                                    |
| `--name`            | Boolean flag (sets to `#t`)                                                    |
| `--no-name`         | Boolean flag negation (sets to `#f`)                                           |
| `--`                | End-of-options marker; everything after is positional                          |

Source: `lib/core/argparse.esk:23-30`. Unknown flags fall through into the
positional list, so callers can decide whether to reject or forward them.

### `(parse-args argv spec)` → `(list flags-alist positionals-list)`

Returns a two-element list:

- `(car result)`: the alist of `flag-symbol` → `converted-value`. Every flag
  in `spec` is present; flags not in `argv` carry their default.
- `(car (cdr result))`: the positional argument strings in declaration order.

Type coercion (`convert-value`, line 66-72):

- `'string`: pass through
- `'integer`: `string->number`
- `'number`: `string->number`
- `'boolean`: `#t` unless the raw string is exactly `"false"` or `"0"`

### `(arg-get parsed key)` → value

Look up a flag by symbol. Returns the default value if not explicitly set on
the command line.

### `(arg-positional parsed)` → list of strings

Returns the positional arguments preserved in left-to-right order.

### `(arg-has? parsed key)` → boolean

Returns `#t` if the flag is non-null and non-`#f`. This behaviour distinguishes a user setting the value to its default from a user not setting anything. A boolean flag with a default of `#f` returns `#f` from `arg-has?` unless the user explicitly passed `--name`.

### `(argparse-help progname spec)` → string

Renders a Usage line plus one line per spec entry. Intentionally minimal;
callers that want richer help should iterate the spec themselves.

### Worked example: a typical entry point

```scheme
(require core.argparse)

(define spec
  (list (list '--name    'string  "World" "Your name")
        (list '--count   'integer 1       "How many greetings")
        (list '--verbose 'boolean #f      "Verbose output")))

(define args (parse-args (command-line) spec))

(when (arg-get args '--verbose)
  (display "[verbose] running with args: ")
  (display args) (newline))

(let loop ((i 0))
  (when (< i (arg-get args '--count))
    (display "Hello, ") (display (arg-get args '--name)) (newline)
    (loop (+ i 1))))

(when (not (null? (arg-positional args)))
  (display "Files to process: ")
  (display (arg-positional args)) (newline))
```

### Edge cases

- `--name` with no following token: the flag is silently skipped
  (`argparse.esk`).
- Unknown flag like `--bogus`: the literal string `"--bogus"` ends up in
  `arg-positional`. There is no warning.
- `--` consumes itself and forces all subsequent tokens (including ones that
  look like flags) into positional.
- Single-dash flags (`-v`) are *not* recognised at v1.2. They fall through to positional. Long-form (`--verbose`) is the only supported flag style.

### Cross-references

- `(command-line)` is the codegen builtin that returns the original `argv` as
  a list of strings.
- For programs that want richer help / subcommands, treat `parse-args` as the
  flag layer and dispatch on `(car (arg-positional args))`.

---

## 9. `core.url`

**Source**: [`lib/core/url.esk`](../lib/core/url.esk) (encoder/decoder) plus
the system-builtin `url-parse` in
[`lib/core/system_builtins.c`](../lib/core/system_builtins.c) lines 2286-2370.
**Auto-loaded**: yes, via `(require stdlib)`.
**Direct import**: `(require core.url)`.

RFC 3986 percent-encoding for URL components, plus a one-shot URL parser. The
encoder is UTF-8-aware: non-ASCII codepoints are percent-encoded as their
UTF-8 byte sequence per RFC 3986 §2.5.

### Provided symbols

```scheme
(provide url-encode url-decode base64url-encode base64url-decode)
```

(Source: `lib/core/url.esk:20`. Note that `base64url-encode` and
`base64url-decode` are re-exported here even though their underlying primitive
(`base64-encode-string`) lives in `core.data.base64`.)

`url-parse` is *not* in the `provide` list because it is a codegen builtin
(no `.esk` wrapper).

### `(url-encode str)` → string

Percent-encodes every byte of `str` except the RFC 3986 unreserved set
`[A-Za-z0-9-_.~]`. Returns the encoded string. Hex digits are upper-case per
RFC 3986 §2.1.

```scheme
(url-encode "hello world")      ; → "hello%20world"
(url-encode "k=v&q=42")         ; → "k%3Dv%26q%3D42"
(url-encode "100% off")         ; → "100%25%20off"
(url-encode "café")             ; → "caf%C3%A9"   (UTF-8 byte sequence for é)
(url-encode "-_.~")             ; → "-_.~"        (all unreserved)
```

The unreserved-set check is `lib/core/url.esk:34-41`. The UTF-8 expansion for
codepoints ≥ 128 is in `encode-codepoint` (lines 45-74) and emits 2/3/4-byte
sequences for codepoints up to `0x10FFFF`.

### `(url-decode str)` → string

Reverses `url-encode`. Each `%XX` triple decodes to the byte `0xXX`. A literal `+` decodes to space for legacy form-encoding compatibility. UTF-8 multibyte sequences are reassembled into the original codepoint. Malformed input (`%` at end, `%` followed by non-hex) passes through literally.

```scheme
(url-decode "hello%20world")    ; → "hello world"
(url-decode "form+data")        ; → "form data"   (+ as space)
(url-decode "caf%C3%A9")        ; → "café"
(url-decode "100%25")           ; → "100%"
(url-decode "abc%")             ; → "abc%"        (trailing % passes through)
(url-decode "%XY")              ; → "%XY"         (non-hex after %)
```

### `(url-parse str)` → alist or `#f`  *(system builtin)*

Parses an `scheme://host[:port][/path][?query][#fragment]` URL into an alist.
Returns `#f` on input that does not have a `://` separator or that has empty
authority.

The alist always carries `"scheme"`, `"host"`, and `"path"` (the path defaults
to `"/"` if absent), and `"port"` if either explicit or the scheme has a
known default (`http` → 80, `https` → 443). It carries `"query"` and
`"fragment"` only when present.

```scheme
(url-parse "https://example.com:8443/path/to?q=1#frag")
;; → (("scheme" . "https")
;;    ("host"   . "example.com")
;;    ("port"   . 8443)
;;    ("path"   . "/path/to")
;;    ("query"  . "q=1")
;;    ("fragment" . "frag"))

(url-parse "https://example.org")
;; → (("scheme" . "https")
;;    ("host"   . "example.org")
;;    ("port"   . 443)
;;    ("path"   . "/"))

(url-parse "not a url")   ; → #f
```

Use a small alist helper to read fields:

```scheme
(define (alist-ref key alist)
  (let ((entry (assoc key alist)))
    (if entry (cdr entry) #f)))

(define u (url-parse "https://example.com:8443/api?v=2"))
(display (alist-ref "host"  u)) (newline)    ; → example.com
(display (alist-ref "port"  u)) (newline)    ; → 8443
(display (alist-ref "query" u)) (newline)    ; → v=2
```

Source: `system_builtins.c`; regression-tested in
`tests/vm/url_parse_surface_regression.esk`.

**Port handling**: The parser refuses ports outside `[0, 65535]` and refuses non-numeric port-like suffixes. In either case the colon and following characters stay part of the host (`system_builtins.c`).

### `(base64url-encode str)` and `(base64url-decode str)`

Documented in [section 10](#10-coredatabase64--base64url-variants).
Re-exported by `core.url` so a single `(require core.url)` covers all
URL-safe encoding needs.

### Worked example: encode a structured query string

```scheme
(require core.url)

(define (encode-pair p)
  (string-append (url-encode (car p)) "=" (url-encode (cdr p))))

(define (string-join xs delim)            ; tiny inline helper
  (cond
    ((null? xs) "")
    ((null? (cdr xs)) (car xs))
    (else (string-append (car xs) delim (string-join (cdr xs) delim)))))

(define qs
  (string-join
    (map encode-pair
         (list (cons "q"      "hello world")
               (cons "filter" "name=alice & status=active")
               (cons "page"   "1")))
    "&"))

(display qs) (newline)
;; → q=hello%20world&filter=name%3Dalice%20%26%20status%3Dactive&page=1
```

Use `(string-join …)` from `core.strings` instead of the inline definition in
real code.

### Cross-references

- For decoding incoming form-data with `application/x-www-form-urlencoded`,
  remember that `url-decode` treats `+` as space; this is intentional for
  form-encoding compatibility.
- For URLs that need percent-decoding *then* JSON parsing, chain
  `(json-parse (url-decode …))`.
- For URL-safe base64, see section 10.

---

## 10. `core.data.base64` — base64url variants

**Source**: [`lib/core/data/base64.esk`](../lib/core/data/base64.esk) (the
standard base64 primitives, pure Eshkol) plus the base64url variants from
[`lib/core/url.esk`](../lib/core/url.esk) built on top.
**Auto-loaded**: yes, via `(require stdlib)` (which pulls in both
`core.data.base64` and `core.url`).
**Direct import**: `(require core.data.base64)` and/or `(require core.url)`.

### Provided symbols (standard base64)

```scheme
(provide base64-encode base64-decode base64-encode-string base64-decode-string
         string->bytes bytes->string base64-char-at base64-value
         string->bytes-helper base64-encode-helper base64-decode-helper base64-remove-padding)
```

(Source: `lib/core/data/base64.esk:5-7`.)

### Provided symbols (base64url)

```scheme
;; from lib/core/url.esk
(provide url-encode url-decode base64url-encode base64url-decode)
```

### Standard base64 (RFC 4648 §4)

| Function                          | Signature                            | Behaviour                                                |
|-----------------------------------|--------------------------------------|----------------------------------------------------------|
| `(base64-encode bytes)`           | byte-list → string                   | Encodes a list of byte values to a padded base64 string  |
| `(base64-decode str)`             | string → byte-list                   | Decodes (padded or unpadded) base64 to a byte list       |
| `(base64-encode-string str)`      | string → string                      | Convenience: encodes the bytes of a string               |
| `(base64-decode-string str)`      | string → string                      | Convenience: decodes to a string                         |
| `(string->bytes str)`             | string → byte-list                   | Per-character `char->integer`                            |
| `(bytes->string bytes)`           | byte-list → string                   | Per-byte `integer->char` then `string-append`            |

The alphabet is `"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"`
(`base64.esk`).

`base64-encode` always emits padding (`=` / `==`); `base64-decode` accepts
both padded and unpadded forms (`base64-remove-padding` walks back from the
tail).

### Base64url (RFC 4648 §5)

The base64url variant is identical to base64 with two character substitutions
and no padding:

- `+` → `-`
- `/` → `_`
- trailing `=` stripped

Use it for JWTs, CSRF tokens, content hashes that travel through query strings
or path segments, and anything else that has to survive URL-encoding without
its own internal substitutions.

#### `(base64url-encode str)` → string

Source: `lib/core/url.esk:210-211`. Implementation:

```scheme
(define (base64url-encode str)
  (b64url-strip-padding (b64url-replace-encode (base64-encode-string str))))
```

#### `(base64url-decode str)` → string

Source: `lib/core/url.esk:213-214`. Accepts both padded and unpadded forms.
Pads back to a length divisible by 4 (`b64url-restore-padding`,
`lib/core/url.esk:193-200`).

```scheme
(define (base64url-decode str)
  (base64-decode-string (b64url-restore-padding (b64url-replace-decode str))))
```

### Worked example: encode/decode round-trips

```scheme
(require stdlib)

(define samples (list "" "f" "fo" "foo" "foob" "fooba" "foobar"
                       "Hello, World!" "??>?<"))

(for-each
  (lambda (s)
    (let ((roundtrip (base64url-decode (base64url-encode s))))
      (display "input: ")  (display s)
      (display "  enc: ")  (display (base64url-encode s))
      (display "  ok: ")   (display (string=? s roundtrip))
      (newline)))
  samples)
```

(Source: regression-tested by
`tests/v1_2_edge_cases/base64url_test.esk:27-35`.)

Sample output for `(base64url-encode "??>?<")` is `"Pz8-Pzw"`. The `-` appears where a standard-base64 encoder would emit `+`. This confirms the URL-safe substitution.

### Edge cases

- `(base64-encode '())` → `""`.
- `(base64-decode "")` → `'()` (empty byte list); `(base64-decode-string "")` → `""`.
- `(base64url-encode "")` → `""`.
- `(base64url-decode "SGVsbG8=")` → `"Hello"` — canonical padded form is
  accepted.
- `(base64url-decode "SGVsbG8")` → `"Hello"` — unpadded form is also
  accepted.
- The `=`-character in `base64-value` decodes to `0` (padding). The strip and restore step ensures it never reaches `base64-decode-helper` on the URL-safe path.

### Cross-references

- For raw-byte handling (rather than string round-trip) use
  `base64-encode` and `base64-decode` directly; they operate on byte lists.
- For non-text payloads (image bytes, signed-cookie keys), prefer
  `base64url-encode` over `base64-encode` because the result fits in a URL
  query string with no further escaping.

---

## 11. `call-with-values` finalisation (codegen builtin)

**Source**: parser dispatch at `lib/frontend/parser.cpp, 3309-3363`;
codegen at `lib/backend/llvm_codegen.cpp`.
**Module require line**: none — `call-with-values` is a parser-recognised
special form, available everywhere.

`call-with-values` is the R7RS multiple-return-value plumbing primitive. The
v1.2-scale work was *not* the introduction of the form (it has existed since
v1.1) but the **named-consumer resolution fix** logged in
[`CHANGELOG.md:758`](../CHANGELOG.md) and the **stdlib-named consumer
routing** at line 718.

### Surface

```scheme
(call-with-values producer consumer)
```

- `producer`: a thunk (zero-argument procedure) that returns either a single
  value or multiple values via `(values v1 v2 …)`.
- `consumer`: a procedure that receives the producer's values as its
  arguments.

The codegen handles three cases:

1. `producer` returns no values via `(values)`: `consumer` is called with no
   arguments (`llvm_codegen.cpp`).
2. `producer` returns exactly N values via `(values v1 … vN)`: `consumer` is
   called with N arguments — there is a small switch over N
   (`llvm_codegen.cpp`).
3. `producer` returns a single ordinary value: `consumer` is called with one
   argument.

### What v1.2-scale fixed

Before the named-consumer routing fix, an expression like

```scheme
(call-with-values
  (lambda () (values 1 2 3))
  list)         ; consumer is the named stdlib function `list`
```

failed because the codegen could not resolve the bare symbol `list` to its
honest first-class procedure value (the symbol resolution wandered into the
inline-expansion path used for direct calls). The fix at `llvm_codegen.cpp`
forces bare-symbol consumers to evaluate as honest values, so any stdlib
function that takes the right number of arguments can sit in the consumer
slot.

### `(values v1 …)` → multi-value

Companion form: `values` packages zero or more results so that a downstream
`call-with-values` consumer can deconstruct them. Outside a `call-with-values`
context, `(values x)` is equivalent to `x` and `(values)` produces an
"unspecified" / discarded value.

### Worked example: pair-returning division

```scheme
;; A producer that returns both quotient and remainder.
(define (divmod a b)
  (values (quotient a b) (remainder a b)))

;; Consumer destructures the two return values.
(call-with-values
  (lambda () (divmod 17 5))
  (lambda (q r)
    (display "quotient: ") (display q) (newline)
    (display "remainder: ") (display r) (newline)))
;; → quotient: 3
;; → remainder: 2
```

### Worked example: stdlib-named consumer (the v1.2 fix in action)

```scheme
(define triple-as-list
  (call-with-values
    (lambda () (values 1 2 3))
    list))                                ; bare-symbol stdlib consumer

(display triple-as-list) (newline)        ; → (1 2 3)
```

Prior to the v1.2 routing fix this raised a "consumer is not a procedure" or
"Unknown function" error. After the fix it returns `(1 2 3)`.

### Cross-references

- For exception-based multi-value plumbing (return-and-continuation), see
  `guard` / `raise` and `call-with-current-continuation`.
- `dynamic-wind` does *not* interact with `values` — the multi-value packet
  flows through the call frame, not through the wind protocol.

---

## 12. Cross-references and module loading

### Which modules are auto-loaded by `(require stdlib)`?

Inspect `lib/stdlib.esk` for the canonical list. As of v1.2.1-scale, the
auto-loaded set includes:

- `core.io`
- `core.operators.arithmetic`, `core.operators.compare`
- `core.logic.predicates`, `core.logic.types`, `core.logic.boolean`
- `core.functional.compose`, `core.functional.curry`, `core.functional.flip`
- `core.control.trampoline`
- `core.list.*` (compound, generate, transform, query, sort, higher_order,
  search, convert)
- `core.strings`
- `core.files`
- `core.sexp`
- `core.json`
- `core.data.csv`, `core.data.dataframe`, `core.data.base64`
- `core.plot`
- `core.reflection`
- `core.url`
- `core.streams`
- `core.json_schema`
- `signal.fft`, `signal.filters`
- `ml.optimization`

Modules that exist but **must be explicitly required** (and are not pulled in
by `stdlib`):

- `core.testing`: testing framework. The comment at `lib/stdlib.esk:64-69`
  explains: baking it into `stdlib.o` triggers symbol-renamer / external-decl
  path interactions that currently mis-handle pre-compiled modules' internal
  state.
- `core.cache`: same family of considerations; opt-in keeps the auto-load
  surface tight.
- `core.argparse`: only useful for programs that read `(command-line)`; no
  reason to pay its load cost in libraries.
- `random.random`: pulls in the distribution-sampling helpers, which most
  programs don't need.
- `lib/agent/regex.esk`: loaded via `(load …)` or by the JIT force-load
  mechanism, not by `(require …)`.

### Which surfaces are codegen builtins (no `require` needed)?

- Time API: `current-time-ns`, `current-timestamp`, `format-iso8601`,
  `parse-iso8601`, `format-relative`, `local-timezone-offset`,
  `monotonic-time-ms`.
- PRNG isolation: `make-prng`, `prng-random`, `prng-random-integer`, `prng?`,
  and the global `set-random-seed!`.
- Reflection: `procedure-arity` and `type-name` (the `.esk`-level `describe`
  in `core.reflection` uses `procedure-arity`).
- URL parser: `url-parse`.
- Multi-value plumbing: `call-with-values`, `values`.

### Self-check methodology

For each procedure cited above, the symbol was verified to be present in the
implementing file's `(provide …)` block (for `.esk` modules) or in the codegen
dispatch table (for builtins). The `function_return_types` table in
`lib/backend/llvm_codegen.cpp` and the `vm_prelude_cache.h`
exported-name lists serve as secondary cross-references for the codegen-builtin
surfaces.

Modules from the original brief that turned out not to exist under the listed
name:

| CHANGELOG label   | Actual location                                                  |
|-------------------|------------------------------------------------------------------|
| `core.time`       | Not a module. Codegen builtins in `lib/core/system_builtins.c`.  |
| `core.regex`      | Lives at `lib/agent/regex.esk` (not `lib/core/`).                |
| `core.random`     | Lives at `lib/random/random.esk` (not `lib/core/`); per-stream isolation primitives are codegen builtins backed by `lib/core/prng.cpp`. |
| `core.control` (call-with-values) | `call-with-values` is a parser-recognised special form, not a stdlib module. `lib/core/control/trampoline.esk` exists but only provides `trampoline`, `bounce`, `done`. |
| `core.memoize`    | Lives at `lib/core/cache.esk` (the CHANGELOG and brief use "cache" and "memoize" interchangeably; the actual module is `core.cache`). |

### Where to look next

- The v1.2 hardening trail (audit blockers each of these modules closed)
  lives in [`HARDENING.md`](HARDENING.md) and in the v1.2.x sections
  of [`RELEASE_NOTES.md`](../RELEASE_NOTES.md).
- The standalone VM's surface for some of the same primitives differs in shape. `regex-match-groups` returns a list in the LLVM/JIT surface but an alist in the VM surface, for example. Cross-check `tests/vm/regex_surface_regression.esk` and the per-target tests under `tests/vm/` before porting code between targets.
- For changes in v1.3-evolve and later, follow the per-release section of
  [`CHANGELOG.md`](../CHANGELOG.md).

---

## Appendix B: Infrastructure stdlib modules

The current stdlib ships seventeen infrastructure-oriented modules that the main sections above only listed by name. The signatures below come directly from each module's `(provide …)` block cited in the table. The "Auto-loaded" column states whether `(require stdlib)` pulls the module in or whether an explicit `(require ...)` line is needed. The exact set of auto-loaded modules is the `(require …)` chain in `lib/stdlib.esk`.

| Module | File | Auto-loaded? | Public surface |
|---|---|---|---|
| `core.merkle` | `lib/core/merkle.esk` | **No** — `(require core.merkle)` | Content hashing + Merkle proofs + CAS |
| `core.metrics` | `lib/core/metrics.esk` | **No** — `(require core.metrics)` | Prometheus-style counters / gauges / histograms |
| `core.http_server` | `lib/core/http_server.esk` | **No** — `(require core.http_server)` | Standard HTTP request parsing + health/ready/metrics responses |
| `core.logging` | `lib/core/logging.esk` | **No** — `(require core.logging)` | JSONL structured logging |
| `core.capabilities` | `lib/core/capabilities.esk` | Yes | Hosted allow-list capability policy |
| `core.collections` | `lib/core/collections.esk` | **No** — `(require core.collections)` | Priority queue, hash set, deque |
| `core.channels` | `lib/core/channels.esk` | **No** — `(require core.channels)` | Go-style bounded channels |
| `core.threads` | `lib/core/threads.esk` | **No** — `(require core.threads)` | POSIX-mutex / condvar / semaphore / barrier / thread primitives |
| `core.plot` | `lib/core/plot.esk` | Yes | Terminal sparkline / bar chart / histogram |
| `core.sexp` | `lib/core/sexp.esk` | Yes | S-expression string + canonical-string formatters |
| `core.files` | `lib/core/files.esk` | Yes | Path-component helpers + atomic-write |
| `core.testing` | `lib/core/testing.esk` | **No** — `(require core.testing)` | `check-*` assertions + `run-tests` |
| `core.manifold` | `lib/core/manifold.esk` | Yes | Constant-curvature Riemannian manifolds: exp/log maps, geodesic distance, metric, Christoffel, Ricci, Riemann |
| `core.distributed` | `lib/core/distributed.esk` | **No** — `(require core.distributed)` | Lamport/vector clocks, counters, OR-Set, LWW register/map, RGA sequence |
| `core.msgpack` | `lib/core/msgpack.esk` | **No** — `(require core.msgpack)` | MessagePack bytevector encoder/decoder substrate |
| `core.protobuf` | `lib/core/protobuf.esk` | **No** — `(require core.protobuf)` | Protocol Buffers (proto3): `.proto` parser, schema compiler, generated encoders/decoders |
| `core.utf8` | `lib/core/utf8.esk` | **No** — `(require core.utf8)` | Strict UTF-8 validation shared by the wire formats |
| `core.memory` | `lib/core/memory.esk` | **No** — `(require core.memory)` | Append-only, content-addressed, hash-chained, CRDT-merged event log |
| `core.memory_store` | `lib/core/memory_store.esk` | **No** — `(require core.memory_store)` | Durable fsync-on-append file backing for a `core.memory` log |

### B.1 `core.merkle`

```scheme
(require core.merkle)
```

Exports (`merkle.esk`):

```scheme
(provide
  ;; Hash
  fnv1a-64 hash->hex
  ;; Merkle tree
  merkle-leaf merkle-leaf? merkle-inode? merkle-root merkle-data
  merkle-tree merkle-tree-with-hash
  merkle-leaves
  merkle-proof merkle-verify
  ;; Content-addressable store
  make-cas make-cas-with-hash cas? cas-put! cas-get cas-has? cas-size cas-keys)
```

Key entry points:

- `(fnv1a-64 bytes-or-string) → int64`: non-cryptographic 64-bit hash. The inner loop is in `lib/core/merkle.c` to get correct uint64 overflow semantics (the Eshkol-side implementation truncated on bignum modulo for inputs ≥ 2⁵³).
- `(hash->hex h) → string`: 16-character hex encoding of a 64-bit hash.
- `(merkle-tree leaf-list [hash-fn]) → root`: builds a balanced Merkle tree; `hash-fn` defaults to `fnv1a-64`. Returns the root node.
- `(merkle-root tree) → hash`: accessor.
- `(merkle-proof tree leaf-index) → proof-list`: sibling-hash chain from leaf to root.
- `(merkle-verify proof leaf root-hash) → bool`: verify a proof against a claimed root.
- Content-addressable store: `(make-cas [hash-fn])` returns a hash → blob store; `(cas-put! cas blob)` returns the hash; `(cas-get cas hash)` returns the blob or `#f`.

### B.2 `core.metrics`

```scheme
(require core.metrics)
```

Exports (`metrics.esk`):

```scheme
(provide make-counter counter-inc! counter-add!
         make-gauge gauge-set! gauge-inc! gauge-dec!
         make-histogram histogram-observe! histogram-buckets
         metrics-register! metrics-render metrics-reset!
         metric-name metric-help metric-kind)
```

Counters are monotonically non-decreasing, and gauges can move in either direction. Histograms validate strictly increasing numeric buckets and render cumulative `_bucket`, `_count`, and `_sum` samples. Metric names and label names are validated against the Prometheus identifier shape, label arity is checked on update, and `metrics-render` escapes HELP text and label values for Prometheus exposition format. `metrics-register!` adds a metric to the global registry. `metrics-render` produces a string suitable for HTTP `GET /metrics`.

### B.3 `core.logging`

```scheme
(require core.logging)
```

Exports (`logging.esk`):

```scheme
(provide log-debug log-info log-warn log-error
         log-set-level! log-set-output!
         log-with-trace!
         log-level log-output-port)
```

JSON-Lines structured logging. Each call emits a single line with `level`, `ts` (ISO-8601), and any additional key/value pairs the caller passes. User fields may not reuse the reserved logger keys `ts`, `level`, `msg`, or `trace_id`. `log-set-output!` accepts an output port, a path string, or `#f` to return to `current-output-port`; path-string sinks are closed when the sink is changed again. `log-set-level!` thresholds at `'debug` / `'info` / `'warn` / `'error`. `log-with-trace!` enables a `trace_id` field that propagates through nested calls and is restored after normal returns or raised errors, useful for request-scoped logging.

### B.4 `core.collections`

```scheme
(require core.collections)
```

Exports (`collections.esk`):

```scheme
(provide
  make-pq pq-push! pq-pop! pq-peek pq-size pq-empty?
  make-set set-add! set-remove! set-contains? set-size
  set->list set-clear! set-union set-intersect set-difference
  make-deque deque-push-front! deque-push-back!
  deque-pop-front! deque-pop-back!
  deque-peek-front deque-peek-back
  deque-size deque-empty? deque->list)
```

The priority queue is a binary min-heap backed by a growable vector. The optional third argument to `make-pq` is a comparator with the usual `(<0 / 0 / >0)` contract. It defaults to scalar subtraction. The hash-set is backed by `core.hash-table`. The deque is a circular buffer that grows by doubling.

### B.5 `core.channels`

```scheme
(require core.channels)
```

Exports (`channels.esk`):

```scheme
(provide
  make-channel channel? channel-capacity channel-len channel-closed?
  channel-send! channel-recv!
  channel-try-send! channel-try-recv!
  channel-close!
  channel-closed-sentinel)
```

Bounded MPSC-style channels for coordinating `parallel-map` workers. `(make-channel cap)` creates an open channel with capacity ≥ 1. `channel-send!` and `channel-recv!` block, while `channel-try-send!` and `channel-try-recv!` return `#f` on contention. After `channel-close!`, send raises, recv drains buffered items, and subsequent recvs return `(channel-closed-sentinel)`.

### B.6 `core.threads`

```scheme
(require core.threads)
```

Exports (`threads.esk`):

```scheme
(provide
  make-mutex mutex-lock! mutex-trylock! mutex-unlock! mutex-destroy! with-mutex
  make-condvar condvar-wait! condvar-wait-timeout! condvar-signal!
  condvar-broadcast! condvar-destroy!
  make-semaphore semaphore? semaphore-acquire! semaphore-try-acquire!
  semaphore-release! semaphore-value semaphore-destroy!
  make-barrier barrier? barrier-wait! barrier-parties barrier-generation
  barrier-destroy!
  make-thread thread-join thread? thread-result-ready?)
```

POSIX-pthread wrappers. Counting semaphores (blocking, try and timed acquire) and reusable generation-counted barriers are built on the same mutex and condition variable; see [reference/stdlib/threads.md](reference/stdlib/threads.md). Mutexes are recursive (SRFI 18-compatible: re-entering the same mutex from the same thread does not deadlock). `make-thread` spawns the thunk on a thread-pool worker. `thread-join` blocks until completion. The Windows path is currently stubbed (returns `NULL` or an error from every entry point pending the v1.4-platform program).

### B.7 `core.plot`

```scheme
(require core.plot)
```

Exports (`plot.esk`):

```scheme
(provide sparkline bar-chart histogram)
```

Terminal-side numeric visualisation. `(sparkline xs)` returns a Unicode block-character string for an inline summary. `(bar-chart pairs)` produces a multi-line bar chart. `(histogram xs bins)` bins a sample into a column chart. All three return strings. The caller chooses what to do with the output (`display`, `string-append` into a log line, etc.).

### B.8 `core.sexp`

```scheme
(require core.sexp)
```

Exports (`sexp.esk`):

```scheme
(provide sexp->string
         sexp->canonical-string)
```

`sexp->string` is a readable formatter that preserves source-like whitespace. `sexp->canonical-string` is the canonical form: deterministic key ordering for hash-tables, no insignificant whitespace, sorted alists. The canonical form is intended for content-hashing via `core.merkle` (matching s-exprs hash to the same `fnv1a-64`).

### B.9 `core.files`

```scheme
(require core.files)
```

Exports (`files.esk`):

```scheme
(provide path-directory with-atomic-output-file atomic-write-file)
```

- `(path-directory path) → string`: returns the directory component (uses `"."` for relative paths without a slash).
- `(file-stat path) → list or #f`: returns `(size mtime-seconds type mtime-nanoseconds device inode)`; `type` is `"f"`, `"d"`, `"l"`, or `"?"`. The first three fields retain the historical positional contract, while the appended nanosecond timestamp and device/inode identity remain stable across the native and VM engines.
- `(atomic-write-file path data)`: writes via a temp file in the same directory then `rename(2)`s into place; safe against torn writes on crash.
- `(with-atomic-output-file path proc)`: opens a temp file, calls `(proc port)`, then atomically renames to `path` on normal return; returns `#f` if publication fails and deletes the temp on exception.

### B.10 `core.testing`

```scheme
(require core.testing)   ; explicit — not auto-loaded by (require stdlib)
```

Exports (`testing.esk`):

```scheme
(provide register-test
         check-equal? check-true check-false
         check-approx assert-close certify-kernel check-raises
         run-tests reset-tests!
         *tests* *test-pass-count* *test-fail-count*
         *current-test-fails* *current-test-name*)
```

A minimal test harness. `(register-test name thunk)` adds a test to the global registry. `(run-tests)` invokes them all and returns `(values pass-count fail-count)`. Inside a thunk, `check-equal?`, `check-true`, `check-false`, `check-approx` (with tolerance), and `check-raises` (with expected exception kind) record per-test failure messages without aborting the whole batch. `(assert-close actual expected tolerance)` returns a boolean using absolute tolerance below magnitude one and relative tolerance otherwise. `(certify-kernel name actual expected tolerance)` returns that boolean for kernel gates whose exit code is the primary verdict. It is silent and leaves diagnostic `PASS:`/`FAIL:` reporting to its caller.

Not auto-loaded because baking `core.testing` into `stdlib.o` triggers the symbol-renamer / external-decl path interactions documented at `lib/stdlib.esk:64-69` (embedded test fixtures end up with duplicate `_*tests*` globals in the user's object file).

### B.11 `core.manifold`

```scheme
(require core.manifold)
```

Exports (`manifold.esk`):

```scheme
(provide make-euclidean-manifold make-hyperbolic-manifold make-spherical-manifold
         manifold-exp-map manifold-log-map manifold-distance
         manifold-parallel-transport manifold-curvature
         manifold-dimension manifold-type)
```

Manifold operations for Riemannian computation. The three constructors return tagged manifold values. `manifold-exp-map` / `manifold-log-map` / `manifold-distance` / `manifold-parallel-transport` / `manifold-curvature` are dispatched on the manifold type.

The current v1.2 implementation is a placeholder layer in which `manifold-dimension` and `manifold-type` return constants pending the native VM ops planned for v1.3-evolve. For actual gradient-descent-on-manifolds workflows, build on top of `core.manifold` directly together with `gradient` / `tensor-*` and the exact-numeric tower. A higher-level Riemannian-training API ships in v1.3-evolve along with the native VM ops.

### B.12 `core.capabilities`

```scheme
(require core.capabilities)
```

Exports (`capabilities.esk`):

```scheme
(provide capability-install-policy!
         capability-clear-policy!
         capability-policy
         capability-policy-active?
         capability-allowed?
         capability-require!)
```

Hosted capability policy for v1.3 production surfaces. With no installed
policy (`#f`), checks allow by default so existing v1.2 code keeps running.
Installing an allow-list activates deny-by-default behaviour: any capability
symbol not present in the list raises through `capability-require!`. Hooks
cover agent subprocess/shell, HTTP/network, Unix-socket, SQLite FFI, hosted
environment reads/writes, and generated file-port opens. The hosted runtime
also mirrors the active allow-list so core file I/O builtins require
`file-read` for metadata/read paths and `file-write` for write/delete/rename
paths.

### B.13 `core.http_server`

```scheme
(require core.http_server)
```

Exports (`http_server.esk`):

```scheme
(provide http-request-line
         http-request-method
         http-request-target
         http-request-path
         http-request-query
         http-request-version
         http-request-header
         http-request-content-length
         http-request-body
         http-request-body-too-large?
         http-max-request-body-size
         http-response
         http-response?
         http-response-status
         http-response-content-type
         http-response-body
         http-route
         http-route-request
         http-standard-response
         http-server-respond-response
         http-server-respond-standard)
```

Small routing helpers for the hosted HTTP server builtins. The parser extracts the request line, method, request target, query-stripped path, query string, HTTP version, headers, and body from raw HTTP request text returned by `http-server-accept`. `http-request-content-length` parses valid decimal `Content-Length` headers, and `http-request-body-too-large?` checks the 10 MiB `http-max-request-body-size` cap. Responses are `(status content-type body)` tuples with accessors. `http-route` creates `(method path handler)` route tuples. `http-route-request` dispatches exact method/path matches to handlers and converts handler exceptions or malformed handler returns to 500 responses. If no custom route matches, it falls back to `http-standard-response`, which serves `GET /health`, `GET /ready`, and `GET /metrics`. Other methods on those standard paths return 405, unknown routes return 404, and malformed request lines return 400. Invalid `Content-Length` returns 400 and oversized request bodies return 413 before custom handlers run. `http-server-respond-response` and `http-server-respond-standard` send those responses through `http-server-respond`.

### B.14 `core.distributed`

```scheme
(require core.distributed)
```

Exports (`distributed.esk`):

```scheme
(provide
  lamport-zero lamport-tick lamport-merge lamport-recv lamport-before?
  vector-clock-empty vector-clock-ref vector-clock-set vector-clock-tick
  vector-clock-merge vector-clock-compare vector-clock-before?
  vector-clock-after? vector-clock-concurrent? vector-clock-equal?
  vector-clock-nodes
  make-g-counter g-counter-counts g-counter-inc g-counter-value
  g-counter-merge
  make-pn-counter pn-counter-positive pn-counter-negative pn-counter-inc
  pn-counter-dec pn-counter-value pn-counter-merge
  make-or-set or-set-adds or-set-removes or-set-clock or-set-add
  or-set-remove or-set-member? or-set-elements or-set-merge
  make-lww-register lww-register-value lww-register-timestamp
  lww-register-writer lww-register-deleted? lww-register-present?
  lww-register-set lww-register-delete lww-register-merge
  make-lww-map lww-map-entries lww-map-set lww-map-remove lww-map-ref
  lww-map-contains? lww-map-visible-entries lww-map-merge
  make-rga rga-root-id rga-entries rga-clock rga-entry-id
  rga-entry-prev rga-entry-value rga-entry-deleted? rga-insert-after
  rga-append rga-delete rga-values rga-last-id rga-merge)
```

Pure value-level distributed-systems substrate for the v1.8/M4 track. Lamport
clocks provide scalar event ordering. Vector clocks are alists of
`(node counter)` entries and compare as `'before`, `'after`, `'equal`, or
`'concurrent`. The G-Counter and PN-Counter are state-based CRDTs whose merge
operation is pairwise-max, so merges are commutative, associative, and
idempotent. OR-Set tracks observed add dots so removes do not erase unseen
concurrent adds. LWW registers and maps use monotonic timestamps plus
canonical writer/value tie-breaks so equal-timestamp merges converge. The RGA
sequence stores insert-after links and tombstones, preserving deterministic
visible order across concurrent inserts and delete merges.

### B.15 `core.msgpack`

```scheme
(require core.msgpack)
```

Exports (`msgpack.esk`):

```scheme
(provide
  msgpack-null msgpack-null?
  msgpack-map msgpack-map? msgpack-map-entries
  msgpack-encode msgpack-decode msgpack-decode-prefix
  msgpack-bytes->bytevector msgpack-bytevector->bytes)
```

Initial MessagePack wire-format substrate for the v1.8 distributed track.
`msgpack-encode` returns a bytevector and `msgpack-decode` consumes exactly one
object from a bytevector, raising on trailing bytes. `msgpack-decode-prefix`
returns `(value next-index)` for stream framing. The supported deterministic
subset is MessagePack nil via `(msgpack-null)`, booleans, exact integers through
the signed/unsigned 32-bit encodings, UTF-8 strings, binary bytevectors, list
arrays, and explicit maps created with `(msgpack-map entries)`.

Maps decode back to the explicit map wrapper so alists are not confused with arrays. Array decode returns lists. Arbitrary vectors are intentionally not an encode surface yet. Vector numeric-slot lowering is tracked separately, so the wire-format module avoids a lossy vector path until that compiler/runtime boundary is fixed.

Text payloads are validated by `core.utf8` (`utf8-require-valid`), the strict
UTF-8 check shared with `core.protobuf`.

#### B.15a `core.protobuf`

```scheme
(require core.protobuf)
```

Exports (`protobuf.esk`):

```scheme
(provide
  protobuf-schema protobuf-schema? protobuf-schema-from-proto protobuf-parse-proto
  protobuf-message protobuf-message? protobuf-message-type
  protobuf-message-entries protobuf-message-unknown
  protobuf-ref protobuf-has?
  protobuf-encode protobuf-decode protobuf-encoder protobuf-decoder
  protobuf-enum-number protobuf-enum-name)
```

The module implements Protocol Buffers (proto3) over bytevectors. Schemas are Eshkol data (`(message NAME (field N name TYPE) ...)`, `(enum NAME (VALUE n) ...)`) or are parsed from proto3 `.proto` text. `protobuf-encoder`/`protobuf-decoder` return the codec closures for one message type. All scalar types, packed and unpacked repeated fields, maps, oneof, explicit and implicit presence, message merging and unknown-field preservation follow the proto3 rules. Malformed input raises a catchable error. Full reference: `docs/reference/stdlib/protobuf.md`.

### B.16 `core.memory`

```scheme
(require core.memory)
```

Exports (`memory.esk`):

```scheme
(provide
  make-memory-log
  memory-append!
  memory-events
  memory-merge
  memory-verify-chain
  memory-verify-events
  memory-fold-lww
  memory-event?
  memory-event-id memory-event-prev memory-event-vclock
  memory-event-node memory-event-type memory-event-payload
  event-content-hash)
```

The append-only event log is **content-addressed**, **hash-chained** and **CRDT-merged** at once. It is built from three modules that already ship. `sha256` from `agent.crypto` provides the addressing. `sexp->canonical-string` from `core.sexp` provides a stable rendering to hash. The RGA / LWW-register / vector-clock layer from `core.distributed` provides the convergence. This is not a wrapper around a database. It is event sourcing expressed in Eshkol values.

Two shapes are all there is to know:

- **Event**: an immutable list `(mem-ev-v1 id prev-hash vclock node type payload)`.
  `id` is `(sha256 (sexp->canonical-string (list node prev vclock type payload)))`,
  the hash of everything *except* the id. Because the body embeds `prev-hash`, the
  log is a hash chain as well as a content-addressed set: change any field of any
  event and its recomputed id no longer matches.
- **Log**: a mutable vector `#(mem-log node-id rga vclock prev-hash)`. Treat it as
  opaque; the accessors below are the interface.

`(make-memory-log node-id)` creates an empty log owned by `node-id` (any
`equal?`-comparable value; a symbol is typical). It takes exactly one argument.

`(memory-append! log type payload)` ticks the log's vector clock, computes the
content hash, chains it to the previous id and RGA-appends. It **mutates `log`** and
returns **the new event**, not the log. The argument order is `(log type payload)`.

`(memory-events log)` returns the events in RGA convergent order.

`(memory-event? ev)` is the predicate. `memory-event-id`, `-prev`, `-vclock`, `-node`, `-type` and `-payload` are the field accessors. `-id` is a lowercase hex sha256 string. `-prev` is `#f` for the first event of a chain.

`(memory-verify-events events)` recomputes every event's id from its body and
returns `#t`, or `(offending-event . reason)` where `reason` is one of
`not-an-event`, `no-id`, `hash-mismatch`. `(memory-verify-chain log)` is the
convenience form over `(memory-events log)`. Verification is independent of
interleave order, so it holds on merged multi-node logs as well as single-node ones.
`(memory-verify-events '())` is `#t`.

`(memory-merge a b)` returns a **new** log whose RGA is the union of the two
(dedup-by-id is inherent to the RGA) and whose vector clock is the pairwise merge.
It is commutative, idempotent, associative and lossless, and the result still passes
`memory-verify-chain`. Note that the merged log inherits `a`'s node id.

`(memory-fold-lww log key)` folds the `value`-typed events whose payload is a pair
`(key . value)` into an LWW register, using append position as the timestamp, and
returns the last-written value for `key` — or `#f` if the key never appears. Because
events are totally ordered even after a merge, this is genuinely last-write-wins over
the log.

`(event-content-hash node prev vclock type payload)` re-derives an event's content hash from its body fields. It is exported so a cross-module consumer can verify integrity without rebuilding an RGA. The streaming `memory-store-audit` of `core.memory_store` is the reason it is public.

```scheme
(require core.memory)
(define la (make-memory-log 'node-A))
(define lb (make-memory-log 'node-B))
(memory-append! la 'episodic '(saw cat))
(memory-append! la 'fact     '(cat is-a animal))
(memory-append! la 'value    (cons 'mood 0.7))
(memory-append! lb 'episodic '(heard dog))
(define m (memory-merge la lb))
(display (length (memory-events m)))   (newline)   ; 4 — lossless
(display (memory-verify-chain m))      (newline)   ; #t
(display (memory-fold-lww m 'mood))    (newline)   ; 0.7
```

The module works under `eshkol-run -r` (JIT) and AOT. It compiles clean under `--strict-types` as of #494, which split `memory-fold-lww` into a Boolean-only key-presence scan and a register-only fold so that neither named-let accumulator changes shape across iterations. The ledger entry is SW-63, closed.

Run-verified examples with stamped output, including the tamper-detection case, are
in [`reference/stdlib/memory.md`](reference/stdlib/memory.md).

### B.17 `core.memory_store`

```scheme
(require core.memory_store)
```

Exports (`memory_store.esk`):

```scheme
(provide make-memory-store
         memory-store?
         memory-store-log
         memory-store-path
         memory-store-open
         memory-store-open-fast
         memory-store-open-durable
         memory-store-open-fast-durable
         memory-store-close!
         memory-store-append!
         memory-store-verify
         memory-store-audit
         memory-store-audit-linear
         memory-store-linear-evidence
         memory-store-count
         memory-store-head
         memory-store-tail
         memory-store-sanitize)
```

The durable half of `core.memory`. The compatibility constructor keeps the
three-vector shape `#(mem-store log path)`. Durable constructors return an
opaque handle that owns a per-journal single-writer lock for its lifetime and
retains the authoritative tail without retaining the historic RGA projection.
`memory-store-log` and `memory-store-path` are its accessors, and both raise a
diagnostic rather than fault when handed a non-store.

Every append is written to an append-only text file and **`fsync`'d before the append returns**, and the in-memory head advances only after that `fsync` succeeds. The order matters, because advancing first leaves the chain referencing a parent that never reached disk if the write fails. One canonical s-expression per line, in the same canonical rendering the ids are hashed over, so the file *is* the chain. Replay re-parses each line and re-derives every hash.

`(memory-store-open node-id path)` opens or creates the chain and replays any existing events strictly: a malformed, torn, hash-invalid, or broken-link row causes the open to fail closed rather than replaying a valid prefix. `(memory-store-open-fast node-id path)` is the compatibility sidecar path. The durable constructors `(memory-store-open-durable node-id path)` and `(memory-store-open-fast-durable node-id path)` additionally take exclusive ownership of the journal. The latter validates the complete file while keeping only count, vector-clock, head, and tail state, so its resident event projection is constant-size. The sidecar is never authoritative: a crash between append and sidecar publication is healed from the journal tail.

`(memory-store-append! store type payload)` is the durable counterpart of
`memory-append!`. Every durable append writes the complete canonical row, flushes
and syncs it before advancing the handle, and refuses writes after close.
`(memory-store-close! store)` releases durable ownership. `(memory-store-count
store)`, `(memory-store-head store)`, and `(memory-store-tail store)` report the
logical count, last id, and complete last event (`#f` on an empty chain).

`(memory-store-verify store)` audits two layers. The first is `core.memory`'s content hashes, which catch a *modified* event. The second is strict linear linkage, which catches a *deleted* one. The first event's `prev` must be `#f` and each event's `prev` must equal its predecessor's id. It returns `#t`, a `core.memory` failure pair, or `((event ID expected-prev PREV) . linkage-broken)`. Linkage is a single-node property. A merged multi-node chain has legitimate forks.

`(memory-store-audit path)` streams the file without rebuilding the RGA and returns
`(ms-audit-v1 #t count forks)`, or `(lineno . reason)` where `reason` is
`unparseable`, `hash-mismatch` or `orphan-parent`.

`(memory-store-audit-linear path)` is the strict single-writer evidence scan. It retains only the previous id, rejects a non-`#f` first parent, forks, broken links, malformed/torn rows, and content-hash mismatches, and returns `(ms-audit-linear-v1 #t count head bytes)`. A missing path is valid empty evidence. The byte count is checked before and after the pass. A changed size returns `(0 . source-changed)` as a diagnostic and does not grant ownership.

`(memory-store-linear-evidence store)` is the ownership-aware form. It requires
an open durable handle and cross-checks the scan's count and head against the
handle before returning evidence. Use it before a rebuild or other mutable
follow-up that needs both file truth and writer ownership.

`(memory-store-sanitize str)` is the v1 payload-string sanitiser. The v1 payload contract is an alist of `(symbol . string|integer)`. Strings must contain no double quotes, no newlines and no non-printable ASCII, because `core.sexp`'s canonical rendering does not escape them and the write path's length argument counts characters rather than UTF-8 bytes. Sanitise at ingest.

The libc bindings are deliberately fixed-arity (`fopen`, `fwrite`, `fflush`,
`fileno`, `fsync`, `fclose`) rather than variadic: a variadic `open` is not safe
through the FFI on ARM64, where variadic arguments go to the stack while a
fixed-signature extern passes them in registers.

Per-function detail with stamped output is in
[`reference/stdlib/memory_store.md`](reference/stdlib/memory_store.md).
