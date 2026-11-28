'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

const root = path.resolve(__dirname, '../..');
const bundlePath = process.argv[2];
if (!bundlePath) {
  process.stderr.write('usage: node product_wasm_embedded_modules_test.cjs <product-bundle.js>\n');
  process.exit(2);
}

async function main() {
  const lines = [];
  const errors = [];
  const bytes = [];
  const mod = await require(path.resolve(bundlePath))({
    print: text => lines.push(String(text)),
    printErr: text => errors.push(String(text)),
    stdout: byte => { if (byte !== undefined && byte !== null) bytes.push(byte); },
    noExitRuntime: true,
  });
  const batch = mod.cwrap('run_program', null, ['string']);
  const evalFn = mod.cwrap('repl_eval', 'string', ['string']);
  const flush = () => {
    try { mod.ccall('fflush', 'number', ['number'], [0]); } catch (_) { /* optional */ }
  };
  function capture(fn) {
    const lineStart = lines.length;
    const errorStart = errors.length;
    const byteStart = bytes.length;
    try { fn(); } catch (error) {
      if (!(error && error.name === 'ExitStatus' && error.status === 0)) throw error;
    }
    flush();
    return {
      lines: lines.slice(lineStart),
      stderr: errors.slice(errorStart),
      stdout: Buffer.from(bytes.slice(byteStart)),
    };
  }
  const runFile = relative => capture(() => batch(fs.readFileSync(path.join(root, relative), 'utf8')));

  const msgpack = runFile('tests/v1_2_edge_cases/msgpack_test.esk');
  assert.match(msgpack.stdout.toString(), /Passed: 42/);
  assert.match(msgpack.stdout.toString(), /Failed: 0/);
  assert.match(msgpack.stdout.toString(), /RESULT: OK/);
  assert.deepEqual(msgpack.stderr, []);

  const utf8 = runFile('tests/v1_2_edge_cases/msgpack_utf8_test.esk');
  assert.match(utf8.stdout.toString(), /MessagePack UTF-8 80 checks/);
  assert.deepEqual(utf8.stderr, []);

  const reset = runFile('tests/vm/logic_registry_reset_vm_regression.esk');
  assert.match(reset.stdout.toString(), /RESULT: PASS/);
  assert.deepEqual(reset.stderr, []);

  const bytevector = runFile('tests/vm/bytevector_constructor_regression.esk');
  assert.match(bytevector.stdout.toString(), /RESULT: PASS/);
  assert.deepEqual(bytevector.stderr, []);

  const aliases = capture(() => batch(`
    (import (only (core.msgpack) msgpack-null?))
    (import (rename (core.msgpack) (msgpack-null make-msgpack-null)))
    (require core.msgpack)
    (require core.msgpack)
    (display (if (msgpack-null? (make-msgpack-null)) "module-imports-ok" "module-imports-failed"))
    (newline)
  `));
  assert.equal(aliases.stdout.toString(), 'module-imports-ok\n');
  assert.deepEqual(aliases.stderr, []);

  const paths = capture(() => batch(`
    (require "./core/msgpack.esk")
    (display (msgpack-decode (msgpack-encode 73))) (newline)
    (display (guard (e (#t (error-object-message e))) (load "../sample.esk"))) (newline)
    (display (guard (e (#t (error-object-message e))) (import "/sample.esk"))) (newline)
  `));
  assert.equal(paths.stdout.toString(), '73\nRefused module reference ../sample.esk\nRefused module reference /sample.esk\n');
  assert.deepEqual(paths.stderr, []);

  mod.eshkolFiles = {
    'local/receipt.esk': '(provide contribution) (define contribution 19)',
    'qualifier/index.esk': '(provide extra) (define extra 23)'
  };
  const project = capture(() => batch(`
    (cond-expand ((and (library (local receipt)) (library (qualifier)))
                  (require local.receipt) (require qualifier)
                  (display (+ contribution extra)) (newline))
                 (else (error "missing project library")))
  `));
  assert.equal(project.stdout.toString(), '42\n');
  assert.deepEqual(project.stderr, []);

  const missing = capture(() => batch(`
    (display "visible-prefix")
    (require core.not-embedded)
    (display "must-not-run")
  `));
  assert.equal(missing.stdout.length, 0, 'batch missing-module refusal executed a visible prefix');
  assert.match(missing.stderr.join('\n'), /module source not found: core\.not-embedded/);

  function evaluate(source) { return capture(() => evalFn(source)); }
  const failedModuleLoad = evaluate('(require core.msgpack) (require core.not-embedded)');
  assert.match(failedModuleLoad.stderr.join('\n'), /module source not found: core\.not-embedded/);
  assert.equal(failedModuleLoad.stdout.toString(), 'Error during evaluation\n');
  const afterModuleFailure = evaluate('(define after-failed-module-load 41)');
  assert.deepEqual(afterModuleFailure.stderr, [], 'the REPL rejected a definition after failed module rollback');
  assert.equal(evaluate('after-failed-module-load').stdout.toString(), '41\n');
  const moduleRetry = evaluate('(require core.msgpack) (msgpack-decode (msgpack-encode 73))');
  assert.deepEqual(moduleRetry.stderr, [], 'the failed load left stale module tracking or imports');
  assert.equal(moduleRetry.stdout.toString(), '73\n', 'the module definitions were not restored by a valid retry');

  evaluate('(define retained 17)');
  evaluate('(define retained-closure (lambda (x) (+ retained x)))');
  evaluate('(define (preserved-named x) (+ x 10))');

  const failedImport = evaluate(`
    (display "visible-prefix")
    (define (preserved-named x) (+ x 100))
    (define (new-procedure x) (+ x 1))
    (require core.not-embedded)
  `);
  assert.match(failedImport.stderr.join('\n'), /module source not found: core\.not-embedded/);
  assert.equal(failedImport.stdout.toString(), 'Error during evaluation\n', 'failed REPL import ran an earlier effect');
  assert.equal(evaluate('retained').stdout.toString(), '17\n');
  assert.equal(evaluate('(retained-closure 5)').stdout.toString(), '22\n');
  assert.equal(evaluate('(preserved-named 5)').stdout.toString(), '15\n', 'failed import committed a named-procedure redefinition');
  const absentNewProcedure = evaluate('new-procedure');
  assert.match(absentNewProcedure.stderr.join('\n'), /undefined variable 'new-procedure'/);
  const recoveredDefinition = evaluate('(define recovered-after-failure 41)');
  assert.deepEqual(recoveredDefinition.stderr, [], 'the session remained poisoned after rollback');
  assert.equal(evaluate('recovered-after-failure').stdout.toString(), '41\n');

  const lateReader = evaluate('(define (read-future-value) future-value)');
  assert.deepEqual(lateReader.stderr, []);
  assert.match(evaluate("(guard (e (#t 'caught)) (read-future-value))").stdout.toString(), /^caught\n$/);
  evaluate('(define future-value 5)');
  assert.equal(evaluate('(read-future-value)').stdout.toString(), '5\n');
  const failedDefinition = evaluate('(define discarded-future 19) (error "rollback")');
  assert.ok(failedDefinition.stderr.length > 0);
  assert.equal(evaluate("(guard (e (#t 'caught)) discarded-future)").stdout.toString(), 'caught\n');
  evaluate('(set! future-value 9)');
  assert.equal(evaluate('(read-future-value)').stdout.toString(), '9\n');

  process.stdout.write('product WASM embedded modules: PASS (42 + 80 checks, reset, constructor, aliases, refusal, rollback)\n');
}

main().catch(error => {
  process.stderr.write(`${error.stack || String(error)}\n`);
  process.exitCode = 1;
});
