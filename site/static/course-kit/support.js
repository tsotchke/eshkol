// Shared Eshkol & Tsotchke Support / Tipping SDK ($TSOTCHKE Solana SPL + Stripe Checkout)
// Drop into any *.eshkol.ai or tsotchke.* site to render a clean, non-intrusive support panel.
(function (global) {
    'use strict';

    const DEFAULT_API = 'https://auth.sicp.eshkol.ai';
    const TSOTCHKE_MINT = '4mbdysBik3jmzD7mt6FGPDsMxnYcxExSQRFjPucdpump';
    const TSOTCHKE_TREASURY = '3vuKcjqows8T19z7amN2XMkSdVcicqBuf5vVa8ZjaVfc';
    const SOLANA_PAY_URI = `solana:${TSOTCHKE_TREASURY}?spl-token=${TSOTCHKE_MINT}&label=Tsotchke%20Corporation&message=Support%20Open%20Eshkol%20%26%20PQC`;

    async function fetchSupportConfig(apiBase) {
        const base = apiBase || DEFAULT_API;
        const isLocal = global.location && (global.location.hostname === '127.0.0.1' || global.location.hostname === 'localhost');
        if (!isLocal) {
            try {
                const r = await fetch(`${base}/api/support/config`, { mode: 'cors' });
                if (r.ok) return await r.json();
            } catch (_) {}
        }
        return {
            ok: true,
            tsotchke: {
                symbol: '$TSOTCHKE',
                network: 'solana-mainnet',
                mint: TSOTCHKE_MINT,
                treasury: TSOTCHKE_TREASURY,
                solana_pay_uri: SOLANA_PAY_URI,
                pqc_billing_api: 'https://api.tsotchke.net/v1/billing/pricing',
                verifiable_workbench: 'https://workbench.tsotchke.net',
            },
            stripe: { enabled: false, mode: 'unconfigured', donate_url: null, presets_cents: [500, 1500, 5000, 10000] },
        };
    }

    async function startStripeTip(amountCents, apiBase, statusEl) {
        const base = apiBase || DEFAULT_API;
        if (statusEl) statusEl.textContent = 'Opening Stripe Checkout...';
        try {
            const r = await fetch(`${base}/api/support/stripe-checkout`, {
                method: 'POST',
                mode: 'cors',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ amount_cents: amountCents, site: global.location ? global.location.hostname : 'eshkol.ai' }),
            });
            const d = await r.json().catch(() => ({}));
            if (r.ok && d.url) {
                global.location.href = d.url;
                return;
            }
            if (statusEl) statusEl.textContent = d.error || 'Card tips unavailable right now — $TSOTCHKE on Solana is live above.';
        } catch (err) {
            if (statusEl) statusEl.textContent = 'Network error contacting Stripe Checkout — $TSOTCHKE on Solana is live above.';
        }
    }

    async function mountSupportPanel(containerId, opts) {
        const el = global.document && global.document.getElementById(containerId);
        if (!el) return;
        const apiBase = (opts && opts.apiBase) || DEFAULT_API;
        const cfg = await fetchSupportConfig(apiBase);
        const t = cfg.tsotchke || {};
        const s = cfg.stripe || {};
        const ghSponsorsUrl = (cfg.github_sponsors && cfg.github_sponsors.org_url) || 'https://github.com/sponsors/Tsotchke-Corporation';

        el.innerHTML =
            '<div class="tsotchke-support-box" style="border:1px solid var(--line,#d8d1c5);border-radius:10px;padding:16px 18px;margin:18px 0;background:var(--pale,#f7f3eb)">' +
            '<div style="display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:8px">' +
            '<strong style="font-size:16px">Support Open Eshkol &amp; Verifiable PQC Infrastructure</strong>' +
            '<span style="font-family:monospace;font-size:11px;opacity:.75">GITHUB SPONSORS · STRIPE · $TSOTCHKE (SOLANA)</span></div>' +
            '<p style="margin:8px 0 12px;font-size:14px;opacity:.85">All Eshkol books, compilers, and browser WASM labs are free and open. Sponsorships and tips directly fund compiler engineering, post-quantum cryptography (<a href="https://workbench.tsotchke.net" target="_blank" rel="noopener">Tsotchke Workbench ↗</a>), and upcoming courses.</p>' +
            '<div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:10px">' +
            `<a class="primary" href="${ghSponsorsUrl}" target="_blank" rel="noopener">Sponsor on GitHub (Tsotchke-Corporation) ↗</a>` +
            `<button type="button" class="secondary" data-copy-treasury="${t.treasury || TSOTCHKE_TREASURY}">Copy $TSOTCHKE Treasury</button>` +
            `<a class="secondary" href="${t.solana_pay_uri || SOLANA_PAY_URI}">Tip via Solana Pay ↗</a>` +
            '<a class="secondary" href="https://api.tsotchke.net/v1/billing/pricing" target="_blank" rel="noopener">Redeem $TSOTCHKE for Moonlab PQC API Credits ↗</a>' +
            '</div>' +
            '<div style="font-family:monospace;font-size:11.5px;opacity:.8;word-break:break-all;margin-bottom:10px">' +
            `Treasury: <code>${t.treasury || TSOTCHKE_TREASURY}</code> · Mint: <code>${t.mint || TSOTCHKE_MINT}</code>` +
            '</div>' +
            '<div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center">' +
            (s.enabled
                ? '<span style="font-size:13px;font-weight:600">One-time card tip (Stripe):</span>' +
                  '<button type="button" class="primary" data-stripe-cents="500">$5</button>' +
                  '<button type="button" class="primary" data-stripe-cents="1500">$15</button>' +
                  '<button type="button" class="primary" data-stripe-cents="5000">$50</button>'
                : '<span style="font-size:12.5px;opacity:.75">Card tips (Stripe) activating shortly — GitHub Sponsors &amp; $TSOTCHKE Solana SPL tips are live now.</span>') +
            '<span class="tsotchke-support-status" style="font-size:12.5px;margin-left:6px"></span>' +
            '</div></div>';

        const statusEl = el.querySelector('.tsotchke-support-status');
        const copyBtn = el.querySelector('[data-copy-treasury]');
        if (copyBtn) {
            copyBtn.addEventListener('click', () => {
                const addr = copyBtn.getAttribute('data-copy-treasury');
                if (navigator.clipboard && navigator.clipboard.writeText) {
                    navigator.clipboard.writeText(addr).catch(() => {});
                }
                const prev = copyBtn.textContent;
                copyBtn.textContent = 'Treasury copied ✓';
                setTimeout(() => { copyBtn.textContent = prev; }, 1600);
            });
        }
        el.querySelectorAll('[data-stripe-cents]').forEach((btn) => {
            btn.addEventListener('click', () => {
                const cents = Number(btn.getAttribute('data-stripe-cents') || 1500);
                startStripeTip(cents, apiBase, statusEl);
            });
        });
    }

    global.TsotchkeSupport = { fetchSupportConfig, startStripeTip, mountSupportPanel, TSOTCHKE_MINT, TSOTCHKE_TREASURY };
})(typeof window !== 'undefined' ? window : globalThis);
