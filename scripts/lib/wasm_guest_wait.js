/* Guest event-loop wait import.
 *
 * The normal VM bundle uses this synchronously only where Atomics.wait is
 * legal (Node or a worker). A JSPI-aware browser embedder replaces the import
 * with WebAssembly.Suspending(setTimeout-based wait) before instantiation.
 * The page main thread therefore never blocks or receives a fabricated delay.
 */
mergeInto(LibraryManager.library, {
  eshkol_guest_wait_ms: function(ms) {
    if (ms <= 0) return 1;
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
