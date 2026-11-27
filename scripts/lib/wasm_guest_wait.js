/* Guest event-loop wait import.
 *
 * The normal VM bundle uses this synchronously only where Atomics.wait is
 * legal (Node or a worker). A JSPI-aware browser embedder replaces the import
 * with WebAssembly.Suspending(setTimeout-based wait) before instantiation.
 * The page main thread therefore never blocks or receives a fabricated delay.
 */
mergeInto(LibraryManager.library, {
  /* Emscripten's Asyncify pass recognizes the __async decorator and expects
   * the import itself to enter Asyncify.handleSleep.  Keep the same import
   * usable by the non-Asyncify build: Node/workers can block with Atomics,
   * while a main-thread browser reports unsupported rather than spinning. */
  eshkol_guest_wait_ms__async: true,
  eshkol_guest_wait_ms: function(ms) {
    if (ms <= 0) return 1;
    if (typeof Asyncify !== 'undefined' && Asyncify.handleSleep) {
      return Asyncify.handleSleep(function(wakeUp) {
        setTimeout(function() { wakeUp(1); }, ms);
      });
    }
    if (typeof Atomics === 'undefined' || typeof SharedArrayBuffer === 'undefined') return 0;
    try {
      if (!Module.__eshkolGuestWaitCell)
        Module.__eshkolGuestWaitCell = new Int32Array(new SharedArrayBuffer(4));
      Atomics.wait(Module.__eshkolGuestWaitCell, 0, 0, ms);
      return 1;
    } catch (_) {
      return 0;
    }
  }
});
