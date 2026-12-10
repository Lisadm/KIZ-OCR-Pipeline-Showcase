import { outcomes, readLabel, reconcileLabels, reportRows, samples } from './model.mjs';
import { buildWorkbook } from './workbook.mjs';

const sampleList = document.querySelector('#sample-list');
const matrix = document.querySelector('#matrix');
const labelTitle = document.querySelector('#label-title');
const ocrText = document.querySelector('#ocr-text');
const payload = document.querySelector('#payload');
const reconcile = document.querySelector('#reconcile');
const download = document.querySelector('#download');
const status = document.querySelector('#status');
const results = document.querySelector('#results');

const selected = new Set(samples.map(sample => sample.id));
const previewButtons = new Map();
let activeReport = [];

function textElement(tag, text, className = '') {
  const element = document.createElement(tag);
  element.textContent = text;
  if (className) element.className = className;
  return element;
}

function setPreview(sample) {
  matrix.src = sample.photo;
  matrix.alt = `Вымышленный код DataMatrix · ${sample.title}`;
  labelTitle.textContent = sample.title;
  ocrText.textContent = sample.ocrText;
  payload.textContent = sample.payload;
  for (const [id, button] of previewButtons) {
    button.setAttribute('aria-pressed', String(sample.id === id));
  }
}

function resetReport() {
  activeReport = [];
  results.replaceChildren();
  download.disabled = true;
  reconcile.disabled = selected.size === 0;
  status.textContent = selected.size
    ? `Выбрано этикеток: ${selected.size}. Запустите сверку.`
    : 'Выберите хотя бы одну этикетку.';
}

function addSample(sample) {
  const row = document.createElement('div');
  row.className = 'sample';
  const preview = document.createElement('button');
  const shouldInclude = document.createElement('input');
  preview.type = 'button';
  preview.append(textElement('strong', sample.title), textElement('span', `GTIN ${readLabel(sample).gtin}`));
  preview.addEventListener('click', () => setPreview(sample));
  previewButtons.set(sample.id, preview);

  shouldInclude.type = 'checkbox';
  shouldInclude.checked = true;
  shouldInclude.setAttribute('aria-label', `Включить в сверку: ${sample.title}`);
  shouldInclude.addEventListener('change', () => {
    if (shouldInclude.checked) selected.add(sample.id);
    else selected.delete(sample.id);
    resetReport();
  });
  row.append(preview, shouldInclude);
  sampleList.append(row);
}

function showResult(row) {
  const item = document.createElement('li');
  item.className = 'result';
  item.dataset.state = row.status;
  const heading = document.createElement('div');
  heading.className = 'result-head';
  heading.append(textElement('strong', row.title), textElement('span', outcomes[row.status], 'result-state'));
  const details = document.createElement('article');
  for (const [name, value] of [['GTIN', row.gtin], ['Артикул OCR', row.article], ['После сверки', row.result]]) {
    const field = document.createElement('div');
    field.append(textElement('p', name), textElement('code', value));
    details.append(field);
  }
  item.append(heading, details);
  return item;
}

reconcile.addEventListener('click', () => {
  activeReport = reconcileLabels(samples.filter(sample => selected.has(sample.id)));
  results.replaceChildren(...activeReport.map(showResult));
  download.disabled = activeReport.length === 0;
  const corrected = activeReport.filter(row => row.status === 'corrected').length;
  const review = activeReport.filter(row => row.status === 'review').length;
  status.textContent = `Строк: ${activeReport.length}. Исправлено: ${corrected}. На проверку: ${review}.`;
});

download.addEventListener('click', () => {
  const workbook = buildWorkbook(reportRows(activeReport));
  const file = new Blob([workbook], { type: 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet' });
  const url = URL.createObjectURL(file);
  const link = document.createElement('a');
  link.href = url;
  link.download = 'kiz-demo-report.xlsx';
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});

samples.forEach(addSample);
setPreview(samples[0]);
resetReport();
