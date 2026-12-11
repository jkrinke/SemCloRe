// Execute the generated review script with a minimal DOM, without npm dependencies.
// Browser layout is outside this test; state transitions and source rendering are not.
'use strict';
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const report = JSON.parse(fs.readFileSync(0, 'utf8'));
class Element {
  constructor(tag) {
    this.tag = tag; this.children = []; this.events = {}; this.textContent = '';
    this.value = ''; this.checked = false;
  }
  append(...items) { this.children.push(...items); }
  replaceChildren(...items) { this.children = items; }
  addEventListener(event, callback) { this.events[event] = callback; }
}
function openReport(data, hash = '#invalid') {
  const elements = new Map();
  const document = {
    getElementById(id) {
      if (!elements.has(id)) elements.set(id, new Element(id));
      return elements.get(id);
    },
    createElement(tag) { return new Element(tag); },
  };
  document.getElementById('report-data').textContent = JSON.stringify(data);
  const window = {location: {hash}};
  const context = {
    document, window,
    history: {replaceState(_state, _title, url) { window.location.hash = url; }},
  };
  vm.runInNewContext(report.script, context);
  return {elements, window, snapshot: () => vm.runInNewContext('JSON.stringify(data)', context)};
}
function assertEmpty(elements, window) {
  assert.equal(elements.get('pairs').children.length, 0);
  assert.equal(elements.get('sources').children.length, 0);
  assert.equal(elements.get('line-note').textContent, '');
  assert.equal(elements.get('validation-details')?.textContent || '', '');
  assert.match(elements.get('selection').textContent, /No accepted pairs/);
  assert.equal(window.location.hash, '#');
  const normalized = elements.get('normalized');
  normalized.checked = !normalized.checked; normalized.events.change();
  assert.equal(elements.get('sources').children.length, 0);
  assert.equal(elements.get('line-note').textContent, '');
}
const {elements, window} = openReport(report.data);
const pairs = elements.get('pairs');
assert.equal(pairs.children.length, report.data.pairs.length);
if (report.data.pairs.length) {
  assert.equal(elements.get('sources').children.length, 2);
  const search = elements.get('search');
  search.value = 'no-such-path'; search.events.input();
  assertEmpty(elements, window);
  search.value = ''; search.events.input();
  pairs.children[0].children[0].children[0].events.click();
  const normalized = elements.get('normalized');
  normalized.checked = true; normalized.events.change();
  assert.ok(elements.get('line-note').textContent.includes('comparison line'));
}
// Synthetic pairs make selection changes observable independently of detector output.
for (const distance of [false, true]) {
  const data = JSON.parse(JSON.stringify(report.data));
  const primary = data.run.config.primary;
  data.run.config.threshold = distance ? 1 : 0;
  data.run.config.validation = {enabled: true};
  data.run.comparators[primary] = {kind: distance ? 'distance' : 'similarity'};
  data.units = ['python', 'java'].flatMap((language, index) =>
    ['left', 'right'].map(side => ({
      id: `${index}-${side}`, root: '.', path: `${language}-${side}`,
      language, start_line: 10, source: `${language} original`,
      comparison_text: `${language} normalized`,
    })));
  data.groups = [];
  data.pairs = [0, 1].map(index => ({
    left: `${index}-left`, right: `${index}-right`, primary_score: index ? 0.8 : 0.2,
    secondary_scores: {}, validation: {decision: index ? 'clone' : 'not_clone'},
  }));
  const before = JSON.stringify(data);
  const {elements: e, window: w, snapshot} = openReport(data, '#1');
  const input = (id, value) => { e.get(id).value = value; e.get(id).events.input(); };
  const assertSelected = index => {
    assert.equal(w.location.hash, `#${index}`);
    assert.equal(e.get('sources').children.length, 2);
    assert.ok(e.get('sources').children[0].children[0].textContent.includes(
      index ? 'java-left' : 'python-left'));
    assert.equal(e.get('validation-details').textContent,
      JSON.stringify(data.pairs[index].validation, null, 2));
  };
  assertSelected(1); // Preserve a valid initial deep link.
  input('search', 'left'); assertSelected(1); // Preserve a still-visible selection.
  input('search', 'python'); assertSelected(0);
  input('search', 'no-such-path'); assertEmpty(e, w);
  input('search', ''); assertSelected(0);
  input('language', 'java'); assertSelected(1);
  input('language', 'missing-language'); assertEmpty(e, w);
  input('language', ''); assertSelected(0);
  input('limit', '0.5'); assertSelected(distance ? 0 : 1);
  input('limit', distance ? '-1' : '2'); assertEmpty(e, w);
  input('limit', ''); assertSelected(0);
  e.get('pairs').children[1].children[0].children[0].events.click();
  assertSelected(1);
  input('search', 'left'); assertSelected(1);
  const normalized = e.get('normalized');
  normalized.checked = true; normalized.events.change();
  assertSelected(1);
  assert.match(e.get('sources').children[0].children[1].children[0].textContent,
    /1  java normalized/);
  assert.equal(snapshot(), before); // Filters never alter accepted pairs.
  assert.equal(e.get('count').textContent, '2 / 2 accepted pairs shown');
  assert.equal(openReport(data, '#99').window.location.hash, '#0');
  data.pairs = [];
  const empty = openReport(data, '#1'); assertEmpty(empty.elements, empty.window);
}
// Effective flags, including overrides, determine the summary independently of a preset.
const summaryData = JSON.parse(JSON.stringify(report.data));
summaryData.units = summaryData.units.map(unit => ({...unit, language: 'python'}));
if (!summaryData.units.length) summaryData.units = [{id: 'unused', language: 'python'}];
const raw = {identifiers: 'none', literals: false, strip_comments: false,
             layout: false, scope: 'full', preserve_calls: 'none'};
const cases = [
  [raw, 'identifiers: none · literals: preserved · comments: preserved · layout: preserved · scope: full'],
  [{...raw, layout: true, strip_comments: true},
   'identifiers: none · literals: preserved · comments: removed · layout: normalized · scope: full'],
  [{...raw, identifiers: 'blind', literals: true, layout: true, strip_comments: true},
   'identifiers: blind · literals: normalized · comments: removed · layout: normalized · scope: full' +
   ' · preserved calls: none · Python soft keywords: legacy'],
  [{...raw, identifiers: 'consistent', scope: 'body', preserve_calls: 'capitalized',
    python_soft_keywords: 'syntax'},
   'identifiers: consistent · literals: preserved · comments: preserved · layout: preserved · scope: body' +
   ' · preserved calls: capitalized · Python soft keywords: syntax'],
];
for (const [representation, expected] of cases) {
  summaryData.run.config.representation = representation;
  const before = JSON.stringify(summaryData);
  const review = openReport(summaryData);
  assert.equal(review.elements.get('representation-summary').textContent, 'Representation · ' + expected);
  assert.equal(review.snapshot(), before);
}
summaryData.run.config.representation = {
  ...raw, identifiers: 'blind', preserve_calls: 'all', rendering: 'syntax',
  brace_style: 'separate', line_filter: 'closing-braces',
};
let summaryReview = openReport(summaryData);
assert.match(summaryReview.elements.get('representation-summary').textContent, /preserved calls: all/);
assert.match(summaryReview.elements.get('threshold-summary').textContent,
  /syntax rendering · separate braces · closing-braces line filter/);
summaryData.run.config.representation = {...raw, preserve_calls: 'all', python_soft_keywords: 'syntax'};
summaryReview = openReport(summaryData);
assert.doesNotMatch(summaryReview.elements.get('representation-summary').textContent, /calls|soft keywords/);
summaryData.run.config.representation = {...raw, identifiers: 'blind'};
summaryData.units.forEach(unit => { unit.language = 'java'; });
summaryReview = openReport(summaryData);
assert.doesNotMatch(summaryReview.elements.get('representation-summary').textContent, /Python/);
delete summaryData.run.config.representation;
assert.equal(openReport(summaryData).elements.get('representation-summary').textContent,
  'Representation · settings not recorded');
console.log('Review script state and rendering checks passed');
