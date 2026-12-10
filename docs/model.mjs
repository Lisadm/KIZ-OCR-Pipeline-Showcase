export const outcomes = {
  confirmed: 'Подтверждён',
  corrected: 'Исправлен',
  review: 'На проверку',
};

const sampleRows = [
  ['00000000000000', 'DEMO-204-01', '42', 'Чёрный'],
  ['00000000000000', 'DEMO-204-01', '42', 'Чёрный'],
  ['00000000000000', 'XDEMO-204-01', '42', 'Чёрный'],
  ['00000000000001', 'DEMO-520-01', '39', 'Синий'],
  ['00000000000001', 'DENO-520-01', '39', 'Синий'],
];

export const samples = sampleRows.map(([gtin, article, size, color], index) => {
  const id = index + 1;
  return {
    id,
    title: `Этикетка ${String(id).padStart(2, '0')}`,
    photo: `./assets/label-${id}.png`,
    ocrText: `БОТИНКИ\nАртикул ${article}\nРазмер ${size}\nЦвет ${color}`,
    payload: `(01)${gtin}(21)DEMO-SERIAL-${id}(91)0000(92)DEMO`,
  };
});

export function readLabel(sample) {
  const code = /^\(01\)([0-9]{14})\(21\)([^()]+)/.exec(sample.payload);
  const gtin = code?.[1] ?? '';
  return {
    id: sample.id,
    title: sample.title,
    article: /^Артикул (.+)$/m.exec(sample.ocrText)?.[1] ?? '',
    size: /^Размер (.+)$/m.exec(sample.ocrText)?.[1] ?? '',
    color: /^Цвет (.+)$/m.exec(sample.ocrText)?.[1] ?? '',
    gtin,
    kiz: code ? `01${gtin}21${code[2]}` : '',
  };
}

export function reconcileLabels(selectedSamples) {
  const rows = selectedSamples.map(readLabel);
  const groups = new Map();
  for (const { gtin, article } of rows) {
    if (!gtin) continue;

    const group = groups.get(gtin) ?? { total: 0, counts: new Map() };
    group.total += 1;
    if (article) group.counts.set(article, (group.counts.get(article) ?? 0) + 1);
    groups.set(gtin, group);
  }

  return rows.map(row => {
    const group = groups.get(row.gtin);
    const consensus = group?.total > 1
      ? [...group.counts].find(([, count]) => count > group.total / 2)?.[0]
      : undefined;
    const status = !consensus ? 'review' : consensus === row.article ? 'confirmed' : 'corrected';
    return { ...row, result: consensus ?? row.article, status };
  });
}

export function reportRows(rows) {
  return [
    ['Этикетка', 'GTIN', 'Артикул OCR', 'Артикул после сверки', 'Размер', 'Цвет', 'КИЗ для 1С', 'Статус'],
    ...rows.map(row => [
      row.title, row.gtin, row.article, row.result, row.size, row.color, row.kiz, outcomes[row.status],
    ]),
  ];
}
