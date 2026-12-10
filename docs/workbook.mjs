const spreadsheetNamespace = 'http://schemas.openxmlformats.org/spreadsheetml/2006/main';
const relationshipNamespace = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships';
const packageNamespace = 'http://schemas.openxmlformats.org/package/2006';
const encoder = new TextEncoder();

function crc32(bytes) {
  let remainder = 0xffffffff;
  for (const byte of bytes) {
    remainder ^= byte;
    for (let bit = 0; bit < 8; bit += 1) {
      remainder = (remainder >>> 1) ^ (remainder & 1 ? 0xedb88320 : 0);
    }
  }
  return (remainder ^ 0xffffffff) >>> 0;
}

function writeZip(entries) {
  const fileParts = [];
  const directoryParts = [];
  let fileSize = 0;
  let directorySize = 0;

  for (const [filename, body] of entries) {
    const name = encoder.encode(filename);
    const data = encoder.encode(body);
    const checksum = crc32(data);
    const local = new DataView(new ArrayBuffer(30));
    local.setUint32(0, 0x04034b50, true);
    local.setUint16(4, 20, true);
    local.setUint16(12, 0x21, true);
    local.setUint32(14, checksum, true);
    local.setUint32(18, data.length, true);
    local.setUint32(22, data.length, true);
    local.setUint16(26, name.length, true);
    fileParts.push(new Uint8Array(local.buffer), name, data);

    const central = new DataView(new ArrayBuffer(46));
    central.setUint32(0, 0x02014b50, true);
    central.setUint16(4, 20, true);
    central.setUint16(6, 20, true);
    central.setUint16(14, 0x21, true);
    central.setUint32(16, checksum, true);
    central.setUint32(20, data.length, true);
    central.setUint32(24, data.length, true);
    central.setUint16(28, name.length, true);
    central.setUint32(42, fileSize, true);
    directoryParts.push(new Uint8Array(central.buffer), name);
    fileSize += local.byteLength + name.length + data.length;
    directorySize += central.byteLength + name.length;
  }

  const end = new DataView(new ArrayBuffer(22));
  end.setUint32(0, 0x06054b50, true);
  end.setUint16(8, entries.length, true);
  end.setUint16(10, entries.length, true);
  end.setUint32(12, directorySize, true);
  end.setUint32(16, fileSize, true);

  const bytes = new Uint8Array(fileSize + directorySize + end.byteLength);
  let offset = 0;
  for (const part of [...fileParts, ...directoryParts, new Uint8Array(end.buffer)]) {
    bytes.set(part, offset);
    offset += part.length;
  }
  return bytes;
}

function escapeText(value) {
  return String(value).replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;');
}

export function buildWorkbook(rows) {
  const sheetRows = rows.map((row, rowIndex) => {
    const rowNumber = rowIndex + 1;
    const cells = row.map((value, column) => {
      const position = String.fromCharCode(65 + column) + rowNumber;
      return `<c r="${position}" t="inlineStr"><is><t xml:space="preserve">${escapeText(value)}</t></is></c>`;
    });
    return `<row r="${rowNumber}">${cells.join('')}</row>`;
  }).join('');
  const widths = [17, 18, 19, 28, 12, 14, 40, 18];
  const columns = widths.map((width, index) =>
    `<col min="${index + 1}" max="${index + 1}" width="${width}" customWidth="1"/>`);

  return writeZip([
    ['[Content_Types].xml', `<Types xmlns="${packageNamespace}/content-types">
      <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
      <Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>
      <Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
    </Types>`],
    ['_rels/.rels', `<Relationships xmlns="${packageNamespace}/relationships">
      <Relationship Id="rId1" Type="${relationshipNamespace}/officeDocument" Target="xl/workbook.xml"/>
    </Relationships>`],
    ['xl/workbook.xml', `<workbook xmlns="${spreadsheetNamespace}" xmlns:r="${relationshipNamespace}">
      <bookViews><workbookView/></bookViews>
      <sheets><sheet name="Сверка" sheetId="1" r:id="rId1"/></sheets>
    </workbook>`],
    ['xl/_rels/workbook.xml.rels', `<Relationships xmlns="${packageNamespace}/relationships">
      <Relationship Id="rId1" Type="${relationshipNamespace}/worksheet" Target="worksheets/sheet1.xml"/>
    </Relationships>`],
    ['xl/worksheets/sheet1.xml', `<worksheet xmlns="${spreadsheetNamespace}">
      <sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/></sheetView></sheetViews>
      <cols>${columns.join('')}</cols><sheetData>${sheetRows}</sheetData><autoFilter ref="A1:H${rows.length}"/>
    </worksheet>`],
  ]);
}
