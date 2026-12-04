// Copyright IBM Corporation 2025, 2026
// SPDX-License-Identifier: MIT

// MathJax configuration for Material for MkDocs, taken from:
// https://squidfunk.github.io/mkdocs-material/reference/math/#mathjax
//
// The reference calls MathJax.startup.output.clearCache() before
// typesetting. With MathJax 4 this discards the fraction stylesheet
// rules that the first typeset has just added, so the bar of every
// displayed fraction disappears. That call is therefore omitted.

window.MathJax = {
  tex: {
    inlineMath: [["\\(", "\\)"]],
    displayMath: [["\\[", "\\]"]],
    processEscapes: true,
    processEnvironments: true
  },
  options: {
    ignoreHtmlClass: ".*|",
    processHtmlClass: "arithmatex"
  }
};

// This integrates MathJax with instant loading.
document$.subscribe(() => {
  MathJax.typesetClear()
  MathJax.texReset()
  MathJax.typesetPromise()
})
