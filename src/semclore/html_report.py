"""Generate an offline review page with source rendered as text.

Python serializes the report as inert JSON; JavaScript builds the review controls
using text nodes. Source snippets and paths must never become executable HTML.
All assets are embedded so opening a report contacts no server. Presentation
filters change only the visible accepted pairs, not the detector's decisions.
"""

from __future__ import annotations

import html
import json

STYLE = """
:root { color-scheme: light dark; font: 16px system-ui, sans-serif; }
body { margin: 2rem; max-width: 1600px; overflow-wrap: anywhere; }
h1 { margin-bottom: .4rem; } .muted { opacity: .7; } .partial { color: #c45111; }
label { display: inline-block; margin: .4rem 1rem .4rem 0; }
input, select, button { font: inherit; padding: .3rem .5rem; }
table { border-collapse: collapse; width: 100%; margin: 1rem 0; }
th, td { text-align: left; vertical-align: top; padding: .5rem; border-bottom: 1px solid #8886; }
th { position: sticky; top: 0; background: Canvas; }
.sources { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 1rem; }
.sources > section { min-width: 0; }
.pair-table { max-height: 70vh; overflow: auto; }
pre { overflow: auto; padding: 1rem; background: #8881; border: 1px solid #8885; }
.path { overflow-wrap: anywhere; } details { margin: 1rem 0; }
@media (max-width: 800px) {
  body { margin: 1rem; } .sources { grid-template-columns: minmax(0, 1fr); }
}
"""

SCRIPT = r"""
'use strict';
// JSON is encoded as inert data. Source paths/text enter DOM through textContent,
// never HTML parsing, event attributes, eval, or external resource loading.
const data = JSON.parse(document.getElementById('report-data').textContent);
const units = new Map(data.units.map(unit => [unit.id, unit]));
const primary = data.run.config.primary;
const secondary = data.run.config.secondary;
const distance = data.run.comparators[primary]?.kind === 'distance';
const calibration = data.run.config.threshold_provenance;
// These controls describe recorded decisions; changing view filters never reruns scoring.
const representation = data.run.config.representation || {};
const renderingNote = representation.rendering === 'syntax' ?
  ` · syntax rendering · ${representation.brace_style} braces` +
  ` · ${representation.line_filter} line filter` : '';
document.getElementById('threshold-summary').textContent =
  `${data.run.config.target || 'unspecified'} similarity · ${primary} ` +
  `${distance ? '≤' : '≥'} ${data.run.config.threshold} · ` +
  `${calibration?.source || 'explicit'} threshold` + renderingNote;
const normalizationNotes = Object.keys(representation).length ? [
  `identifiers: ${representation.identifiers ?? 'not recorded'}`,
  `literals: ${representation.literals ? 'normalized' : 'preserved'}`,
  `comments: ${representation.strip_comments ? 'removed' : 'preserved'}`,
  `layout: ${representation.rendering === 'syntax' ? 'syntax-rendered' :
    (representation.layout ? 'normalized' : 'preserved')}`,
  `scope: ${representation.scope ?? 'not recorded'}`,
] : ['settings not recorded'];
if (representation.layout && !representation.literals && representation.layout_literals) {
  normalizationNotes.push(`layout literals: ${representation.layout_literals === 'preserve' ?
    'preserved' : 'normalized'}`);
}
if (representation.python_whitespace === 'canonical') {
  normalizationNotes.push('Python whitespace: canonical');
}
if (representation.python_dialect === 'python3-then-python2') {
  normalizationNotes.push('Python dialect: Python 3, then Python 2 on syntax rejection');
}
if (representation.identifiers && representation.identifiers !== 'none') {
  normalizationNotes.push(`preserved calls: ${representation.preserve_calls ?? 'none'}`);
  if (data.units.some(unit => unit.language === 'python')) {
    normalizationNotes.push(
      `Python soft keywords: ${representation.python_soft_keywords ?? 'legacy'}`);
  }
}
document.getElementById('representation-summary').textContent =
  'Representation · ' + normalizationNotes.join(' · ');
if (data.run.config.classify_clones) {
  const heading = document.createElement('th'); heading.textContent = 'Clone type';
  document.getElementById('score-headings').append(heading);
}
if (data.run.config.validation?.enabled) {
  const heading = document.createElement('th'); heading.textContent = 'Validation';
  document.getElementById('score-headings').append(heading);
}
const body = document.getElementById('pairs');
const search = document.getElementById('search');
const language = document.getElementById('language');
const limit = document.getElementById('limit');
const normalized = document.getElementById('normalized');
let selected = null;
function element(tag, text) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  return node;
}
function displayScore(value) { return Number(value).toPrecision(6); }
function unitLocation(unit) {
  return unit.root + '/' + unit.path + ':' + unit.start_line +
    (unit.qualified_name ? ' (' + unit.qualified_name + ')' : '');
}
function showPair(pair) {
  if (data.run.config.validation?.enabled) {
    document.getElementById('validation-details').textContent =
      JSON.stringify(pair.validation, null, 2);
  }
  selected = pair;
  const panel = document.getElementById('sources');
  panel.replaceChildren();
  for (const id of [pair.left, pair.right]) {
    const unit = units.get(id);
    const column = element('section');
    column.append(element('h3', unitLocation(unit)));
    let text = normalized.checked ? unit.comparison_text : unit.source;
    const pre = element('pre');
    if (text === undefined) {
      pre.textContent = 'Source text was omitted from this report.';
    } else {
      const lines = text.split(/\r\n|\r|\n/);
      if (lines[lines.length - 1] === '') lines.pop();
      const start = normalized.checked ? 1 : unit.start_line;
      pre.append(element('code',
        lines.map((line, i) => String(start + i) + '  ' + line).join('\n')));
    }
    column.append(pre);
    panel.append(column);
  }
  document.getElementById('selection').textContent =
    primary + ': ' + displayScore(pair.primary_score);
  document.getElementById('line-note').textContent = normalized.checked ?
    'Normalized text uses comparison line numbers.' :
    'Original source uses original file line numbers.';
}
function refresh() {
  body.replaceChildren();
  const visible = [];
  const query = search.value.toLowerCase();
  const bound = limit.value === '' ? null : Number(limit.value);
  data.pairs.forEach((pair, index) => {
    const a = units.get(pair.left), b = units.get(pair.right);
    if (query && !(unitLocation(a) + ' ' + unitLocation(b)).toLowerCase().includes(query)) return;
    if (language.value && a.language !== language.value && b.language !== language.value) return;
    if (bound !== null && Number.isFinite(bound) &&
        (distance ? pair.primary_score > bound : pair.primary_score < bound)) return;
    visible.push({pair, index});
    const row = element('tr');
    const link = element('button', 'View pair ' + (index + 1));
    link.addEventListener('click', () => { showPair(pair); locationHash(index); });
    const action = element('td'); action.append(link); row.append(action);
    for (const unit of [a, b]) {
      const cell = element('td', unitLocation(unit)); cell.className = 'path'; row.append(cell);
    }
    if (data.run.config.classify_clones) row.append(element('td', pair.clone_type || ''));
    if (data.run.config.validation?.enabled) {
      row.append(element('td', pair.validation?.decision || ''));
    }
    row.append(element('td', displayScore(pair.primary_score)));
    secondary.forEach(id => row.append(element('td', displayScore(pair.secondary_scores[id]))));
    body.append(row);
  });
  document.getElementById('count').textContent =
    visible.length + ' / ' + data.pairs.length + ' accepted pairs shown';
  const selection = visible.find(entry => entry.pair === selected) || visible[0];
  if (selection) {
    showPair(selection.pair);
    locationHash(selection.index);
  } else {
    selected = null;
    document.getElementById('sources').replaceChildren();
    document.getElementById('selection').textContent =
      'No accepted pairs match the current filters.';
    document.getElementById('line-note').textContent = '';
    if (data.run.config.validation?.enabled) {
      document.getElementById('validation-details').textContent = '';
    }
    locationHash('');
  }
}
function locationHash(index) { history.replaceState(null, '', '#' + index); }
for (const name of [...new Set(data.units.map(unit => unit.language))].sort()) {
  const option = element('option', name); option.value = name; language.append(option);
}
for (const id of [primary, ...secondary]) {
  const info = data.run.comparators[id];
  if (!info) continue;
  document.getElementById('score-headings').append(element('th', id + ' (' + info.kind + ')'));
}
document.getElementById('limit-label').textContent =
  distance ? 'Maximum primary distance' : 'Minimum primary similarity';
limit.value = data.run.config.threshold;
[search, language, limit].forEach(control => control.addEventListener('input', refresh));
normalized.addEventListener('change', () => { if (selected) showPair(selected); });
const groups = document.getElementById('groups');
data.groups.forEach((group, index) => {
  const entry = element('details');
  entry.append(element('summary',
    'Group ' + (index + 1) + ' — ' + group.members.length + ' units'));
  const list = element('ul');
  group.members.forEach(id => list.append(element('li', unitLocation(units.get(id)))));
  entry.append(list); groups.append(entry);
});
document.getElementById('provenance').textContent = JSON.stringify(data.run, null, 2);
document.getElementById('diagnostics').textContent = JSON.stringify(data.diagnostics, null, 2);
const candidates = data.statistics.candidates || {strategy: 'none'};
document.getElementById('candidate-summary').textContent =
  `Candidate strategy: ${candidates.strategy} · ` +
  `${candidates.guarantee || 'exhaustive'} · ` +
  `${candidates.generated_pairs ?? data.statistics.primary_comparisons} comparisons` +
  (candidates.approximate ? ' · approximate retrieval may omit qualifying pairs' : '');
document.getElementById('timings').textContent =
  JSON.stringify(data.statistics.timings || {}, null, 2);

const index = Number(window.location.hash.slice(1));
selected = Number.isInteger(index) && index >= 0 && index < data.pairs.length ?
  data.pairs[index] : null;
refresh();
"""


def render_html(report: dict) -> str:
    """Return a standalone HTML document containing inert escaped report JSON.

    Escape characters that could terminate the script data element or introduce
    HTML syntax. Client-side source/path insertion must use textContent, not innerHTML.
    No remote assets or telemetry are included. Rendering does not mutate detector
    results; source omission is already reflected by the supplied report records.
    """
    encoded = json.dumps(report, ensure_ascii=True, allow_nan=False)
    encoded = encoded.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    status = html.escape(report["run"]["status"])
    unit = html.escape(report["run"]["config"]["unit"])
    count = len(report["units"])
    validation_details = (
        '<h2>Decision validation</h2><pre id="validation-details"></pre>'
        if report["run"]["config"].get("validation", {}).get("enabled")
        else ""
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy"
content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline';
connect-src 'none'; base-uri 'none'; form-action 'none'">
<title>SemCloRe clone report</title><style>{STYLE}</style></head><body>
<h1>SemCloRe clone report</h1>
<p class="{"partial" if status != "complete" else ""}">
{status} · {count} {unit} units · {len(report["pairs"])} accepted pairs</p>
<p class="muted">The primary comparator decides acceptance.
Secondary scores are additional evidence.</p>
<p id="threshold-summary"></p>
<p id="representation-summary"></p>
<p id="candidate-summary"></p>
<h2>Review accepted pairs</h2>
<label>Path or method <input id="search" type="search"></label>
<label>Language <select id="language"><option value="">All</option></select></label>
<label><span id="limit-label">Score filter</span>
<input id="limit" type="number" step="any"></label>
<p id="count"></p>
<div class="pair-table" tabindex="0" role="region" aria-label="Accepted pairs">
<table><thead><tr id="score-headings"><th>Pair</th><th>Left</th><th>Right</th></tr></thead>
<tbody id="pairs"></tbody></table></div>
<h2 id="selection">Source review</h2>
<label><input id="normalized" type="checkbox">Show normalized comparison text</label>
<p id="line-note" class="muted"></p><div class="sources" id="sources"></div>
{validation_details}
<h2>Connected component groups</h2>
<p class="muted">Group membership does not imply that every pair matched.
Accepted edges remain authoritative.</p>
<div id="groups"></div>
<details><summary>Run provenance</summary><pre id="provenance"></pre></details>
<details><summary>Inclusive wall / local CPU timings (nested phases overlap)</summary>
<pre id="timings"></pre></details>
<details><summary>Diagnostics</summary><pre id="diagnostics"></pre></details>
<script id="report-data" type="application/json">{encoded}</script>
<script>{SCRIPT}</script></body></html>"""
