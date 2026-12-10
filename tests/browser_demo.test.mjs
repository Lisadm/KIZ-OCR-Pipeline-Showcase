import assert from 'node:assert/strict';
import test from 'node:test';
import { outcomes, readLabel, reconcileLabels, reportRows, samples } from '../docs/model.mjs';

test('reads GTIN, KIZ and OCR fields from the prepared label text', () => {
  const first = readLabel(samples[0]);
  assert.equal(first.gtin, '00000000000000');
  assert.equal(first.kiz, '010000000000000021DEMO-SERIAL-1');
  assert.deepEqual([first.article, first.size, first.color], ['DEMO-204-01', '42', 'Чёрный']);
});

test('only corrections with a majority in the same GTIN group replace the OCR article', () => {
  const rows = reconcileLabels(samples);
  assert.deepEqual(rows.map(row => row.status), ['confirmed', 'confirmed', 'corrected', 'review', 'review']);
  assert.equal(rows[2].article, 'XDEMO-204-01');
  assert.equal(rows[2].result, 'DEMO-204-01');
  assert.equal(rows[4].result, 'DENO-520-01');
  assert.deepEqual(reportRows(rows)[3].slice(1, 4), ['00000000000000', 'XDEMO-204-01', 'DEMO-204-01']);
  assert.equal(reportRows(rows)[3].at(-1), outcomes.corrected);
});

test('removing the confirming label leaves the disagreement for review', () => {
  const rows = reconcileLabels([samples[0], samples[2]]);
  assert.deepEqual(rows.map(row => row.status), ['review', 'review']);
  assert.equal(rows[1].result, 'XDEMO-204-01');
});
