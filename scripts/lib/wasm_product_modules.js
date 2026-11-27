/* The checked-in product page loads the sibling module pack before the
 * browser factory. CommonJS consumers resolve the same packaged asset. */
if (!Module['eshkolModulePack'] && typeof process === 'object' &&
    process.versions && process.versions.node && typeof require === 'function' &&
    typeof __dirname === 'string') {
    Module['eshkolModulePack'] = require(require('node:path').join(__dirname, 'eshkol-vm-modules.js'));
}
