// Shared Eshkol Course Backbone — Safe #code=<base64url> Permalink SDK.
// Decodes shared Eshkol snippets into an editor textarea without EVER auto-executing untrusted URL code.
(function (global) {
    'use strict';

    function encodeCode(str) {
        const bytes = new TextEncoder().encode(String(str || ''));
        let bin = '';
        for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
        return btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
    }

    function decodeCode(b64u) {
        const s = String(b64u || '');
        const b64 = s.replace(/-/g, '+').replace(/_/g, '/') + '==='.slice((s.length + 3) % 4);
        const bin = atob(b64);
        const bytes = new Uint8Array(bin.length);
        for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
        return new TextDecoder().decode(bytes);
    }

    function buildPlaygroundUrl(code, baseUrl) {
        const target = baseUrl || 'https://sicp.eshkol.ai/editor.html';
        return `${target}#code=${encodeCode(code)}`;
    }

    function hydrateTextarea(textareaId, statusId) {
        const m = (global.location && global.location.hash ? global.location.hash : '')
            .match(/^#code=([A-Za-z0-9_-]{4,16000})$/);
        if (!m) return false;
        let tries = 0;
        const apply = () => {
            const ta = global.document && global.document.getElementById(textareaId || 'source');
            if (ta) {
                try {
                    ta.value = decodeCode(m[1]);
                    const st = statusId && global.document.getElementById(statusId);
                    if (st) st.textContent = 'Loaded shared Eshkol snippet — review the code and click Run to execute.';
                } catch (_) {}
            } else if (++tries < 40) {
                setTimeout(apply, 100);
            }
        };
        apply();
        return true;
    }

    global.EshkolPermalink = { encodeCode, decodeCode, buildPlaygroundUrl, hydrateTextarea };
})(typeof window !== 'undefined' ? window : globalThis);
