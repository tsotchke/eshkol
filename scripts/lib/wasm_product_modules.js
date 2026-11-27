/* Each version of the factory loads its matching sibling data asset. A host
 * can provide the bytes directly when embedding a fully offline project. */
(function () {
  var filename = 'eshkol-vm-modules.js';
  var startMarker = '\n/* ESHKOL_MODULE_DATA */\n';
  var endMarker = '\n/* ESHKOL_MODULE_DATA_END */';
  function unpack(text) {
    var first = text.indexOf(startMarker);
    var last = text.indexOf(endMarker, first + startMarker.length);
    if (first < 0 || last < 0) throw new Error('Invalid Eshkol module pack');
    var data = JSON.parse(text.slice(first + startMarker.length, last));
    return Object.freeze(Object.assign(Object.create(null), data));
  }
  function install() {
    var cache = globalThis['__eshkolVerifiedModulePacks'];
    if (!cache) cache = globalThis['__eshkolVerifiedModulePacks'] = new Map();
    if (cache.has(ESHKOL_MODULE_PACK_INTEGRITY)) {
      Module['eshkolModulePack'] = cache.get(ESHKOL_MODULE_PACK_INTEGRITY);
      return;
    }
    function retain(text) {
      var pack = unpack(text);
      cache.set(ESHKOL_MODULE_PACK_INTEGRITY, pack);
      Module['eshkolModulePack'] = pack;
    }
    var supplied = Module['eshkolModulePackBytes'];
    if (typeof process === 'object' && process.versions && process.versions.node &&
        typeof require === 'function') {
      var path = locateFile(filename);
      if (typeof path === 'string' && path.startsWith('file:')) path = new URL(path);
      var bytes = supplied || require('node:fs').readFileSync(path);
      var hash = require('node:crypto').createHash('sha384').update(bytes).digest('base64');
      if ('sha384-' + hash !== ESHKOL_MODULE_PACK_INTEGRITY) abort('Eshkol module pack integrity mismatch');
      retain(new TextDecoder('utf-8', {fatal: true}).decode(bytes));
      return;
    }
    addRunDependency('eshkol-module-pack');
    var contents;
    if (supplied) {
      contents = crypto.subtle.digest('SHA-384', supplied).then(function (digest) {
        var hash = btoa(String.fromCharCode.apply(null, new Uint8Array(digest)));
        if ('sha384-' + hash !== ESHKOL_MODULE_PACK_INTEGRITY) throw new Error('Eshkol module pack integrity mismatch');
        return new TextDecoder('utf-8', {fatal: true}).decode(supplied);
      });
    } else {
      contents = fetch(locateFile(filename), {integrity: ESHKOL_MODULE_PACK_INTEGRITY}).then(function (response) {
        if (!response.ok) throw new Error('Unable to load Eshkol module pack (' + response.status + ')');
        return response.text();
      });
    }
    contents.then(function (text) {
      retain(text);
      removeRunDependency('eshkol-module-pack');
    }).catch(function (error) { abort(error.message); });
  }
  var hooks = Module['preRun'];
  Module['preRun'] = hooks ? (Array.isArray(hooks) ? hooks.concat([install]) : [hooks, install]) : [install];
}());
