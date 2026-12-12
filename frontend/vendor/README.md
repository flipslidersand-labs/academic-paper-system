# frontend/vendor

Third-party files served as-is from `/ui/vendor/` (no CDN at runtime, #1037).

## alpine-csp.min.js

- Package: `@alpinejs/csp` 3.17.4 (Alpine.js CSP build; evaluates `x-*` expressions without `eval`/`new Function`)
- Source: `dist/cdn.min.js` of the npm tarball (`npm pack @alpinejs/csp@3.17.4`); byte-identical to
  `https://cdn.jsdelivr.net/npm/@alpinejs/csp@3.17.4/dist/cdn.min.js`
- License: MIT (c) Caleb Porzio and contributors, https://github.com/alpinejs/alpine
- SRI (sha384): `sha384-DQd2BgbtOQrdt/JbxcM+wSb8poOHwsG5W2jbbXskj85r7SWPwqpBFgGGR1devM/D`
  (`tests/test_frontend_cdn_pinned.py` checks it)

Update: `npm pack @alpinejs/csp@<new version>`, replace the file with `dist/cdn.min.js`, and update the version and
SRI here and in `tests/test_frontend_cdn_pinned.py`. Keep the page's expressions inside what the CSP build
supports (no `?.`, `??`, template literals or globals such as `Math` in `x-*` attributes; use methods in `app()`).
