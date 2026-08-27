// GLOBAL STATE
let scanResults = []; // Array of processed image objects
let filesToProcess = []; // List of files queued for processing
let currentProcessIndex = 0;
let isScanning = false;
let isPaused = false;
let currentConfig = {};

// DOM ELEMENTS
const folderPathInput = document.getElementById('folder-path');
const btnScan = document.getElementById('btn-scan');
const btnPause = document.getElementById('btn-pause');
const btnClear = document.getElementById('btn-clear');
const btnExport = document.getElementById('btn-export');
const btnBootstrap = document.getElementById('btn-bootstrap-tesseract');
const progressContainer = document.getElementById('scan-progress-container');
const progressText = document.getElementById('progress-text');
const progressPercent = document.getElementById('progress-percent');
const progressFill = document.getElementById('progress-fill');
const tableBody = document.getElementById('table-body');
const tesseractStatus = document.getElementById('tesseract-status');
const tessPathInput = document.getElementById('tess-path');
const geminiKeyInput = document.getElementById('gemini-key');
const btnToggleKey = document.getElementById('btn-toggle-key');
const engineMiniCPM = document.getElementById('engine-minicpm');
const engineEasyOCR = document.getElementById('engine-easyocr');
const enginePaddle = document.getElementById('engine-paddle');
const engineTesseract = document.getElementById('engine-tesseract');
const engineGemini = document.getElementById('engine-gemini');
const tesseractConfigDiv = document.getElementById('tesseract-config');
const geminiConfigDiv = document.getElementById('gemini-config');

// MODAL ELEMENTS
const imageModal = document.getElementById('image-modal');
const modalImg = document.getElementById('img-modal-target');
const modalCaption = document.getElementById('modal-caption');
const closeModal = document.querySelector('.close-modal');

// ON LOAD
document.addEventListener('DOMContentLoaded', () => {
    loadSettings();
    setupEventListeners();
});

// EVENTS
function setupEventListeners() {
    // Scan click
    btnScan.addEventListener('click', () => {
        if (isScanning) {
            stopScan();
        } else {
            startScan();
        }
    });

    // Pause click
    btnPause.addEventListener('click', togglePause);

    // Clear click
    btnClear.addEventListener('click', clearTable);

    // Export click
    btnExport.addEventListener('click', exportToExcel);

    // Bootstrap local tesseract
    btnBootstrap.addEventListener('click', bootstrapTesseract);

    // Show/hide Gemini API Key
    btnToggleKey.addEventListener('click', (e) => {
        e.preventDefault();
        const type = geminiKeyInput.type === 'password' ? 'text' : 'password';
        geminiKeyInput.type = type;
    });

    // Engine toggle
    engineMiniCPM.addEventListener('change', toggleEngineSubset);
    engineEasyOCR.addEventListener('change', toggleEngineSubset);
    enginePaddle.addEventListener('change', toggleEngineSubset);
    engineTesseract.addEventListener('change', toggleEngineSubset);
    engineGemini.addEventListener('change', toggleEngineSubset);

    // Save inputs on change
    tessPathInput.addEventListener('change', saveSettingsToServer);
    geminiKeyInput.addEventListener('change', saveSettingsToServer);

    // Modal close
    closeModal.addEventListener('click', () => imageModal.style.display = "none");
    imageModal.addEventListener('click', (e) => {
        if (e.target === imageModal) {
            imageModal.style.display = "none";
        }
    });
}

// CONFIGURATION
async function loadSettings() {
    try {
        const res = await fetch('/api/settings');
        const data = await res.json();

        currentConfig = data.config;

        // Fill fields
        folderPathInput.value = currentConfig.last_folder_path || '';
        tessPathInput.value = currentConfig.tesseract_path || '';
        geminiKeyInput.value = currentConfig.gemini_api_key || '';

        if (currentConfig.ocr_engine === 'gemini') {
            engineGemini.checked = true;
        } else if (currentConfig.ocr_engine === 'tesseract') {
            engineTesseract.checked = true;
        } else if (currentConfig.ocr_engine === 'paddle') {
            enginePaddle.checked = true;
        } else if (currentConfig.ocr_engine === 'easyocr') {
            engineEasyOCR.checked = true;
        } else {
            engineMiniCPM.checked = true;
        }
        toggleEngineSubset();

        updateTesseractStatus(data.tesseract_installed, data.local_tesseract_path);
    } catch (e) {
        showToast('Ошибка загрузки настроек с сервера', 'danger');
    }
}

async function saveSettingsToServer() {
    const ocr_engine = document.querySelector('input[name="ocr-engine"]:checked').value;
    const tesseract_path = tessPathInput.value.trim();
    const tessdata_dir = currentConfig.tessdata_dir || './tessdata';
    const gemini_api_key = geminiKeyInput.value.trim();

    try {
        const res = await fetch('/api/settings', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                ocr_engine,
                tesseract_path,
                tessdata_dir,
                gemini_api_key
            })
        });
        const data = await res.json();
        currentConfig = data.config;
    } catch (e) {
        showToast('Не удалось сохранить настройки на сервере', 'danger');
    }
}

function toggleEngineSubset() {
    const engine = document.querySelector('input[name="ocr-engine"]:checked').value;
    if (engine === 'gemini') {
        tesseractConfigDiv.classList.remove('active');
        geminiConfigDiv.classList.add('active');
    } else {
        tesseractConfigDiv.classList.add('active');
        geminiConfigDiv.classList.remove('active');
    }
    saveSettingsToServer();
}

function updateTesseractStatus(installed, localPath) {
    if (installed) {
        tesseractStatus.className = 'status-badge online';
        tesseractStatus.querySelector('.text').innerText = 'Tesseract: Готов';
        if (localPath && !tessPathInput.value) {
            tessPathInput.value = localPath;
        }
    } else {
        tesseractStatus.className = 'status-badge warning';
        tesseractStatus.querySelector('.text').innerText = 'Tesseract: Не настроен';
    }
}

async function bootstrapTesseract() {
    btnBootstrap.disabled = true;
    const oldText = btnBootstrap.querySelector('span').innerText;
    btnBootstrap.querySelector('span').innerText = 'Настройка...';
    showToast('Началась загрузка Tesseract OCR. Пожалуйста, подождите...', 'warning');

    try {
        const res = await fetch('/api/bootstrap-tesseract', { method: 'POST' });
        if (!res.ok) {
            const error = await res.json();
            throw new Error(error.detail || 'Неизвестная ошибка');
        }
        const data = await res.json();
        tessPathInput.value = data.tesseract_path;
        showToast('Tesseract OCR успешно установлен и настроен!', 'success');
        await loadSettings();
    } catch (e) {
        showToast(`Ошибка установки Tesseract: ${e.message}`, 'danger');
    } finally {
        btnBootstrap.disabled = false;
        btnBootstrap.querySelector('span').innerText = oldText;
    }
}

// BATCH RUNNER LOOP
async function startScan() {
    const folder = folderPathInput.value.trim();
    if (!folder) {
        showToast('Укажите путь к папке с изображениями', 'warning');
        return;
    }

    try {
        // Clear queue and get new files
        const res = await fetch('/api/scan-folder', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ folder_path: folder })
        });

        if (!res.ok) {
            const err = await res.json();
            throw new Error(err.detail || 'Ошибка сканирования');
        }

        const data = await res.json();
        filesToProcess = data.images;

        if (filesToProcess.length === 0) {
            showToast('В папке не найдено подходящих изображений (.jpg, .png, etc.)', 'warning');
            return;
        }

        isScanning = true;
        isPaused = false;
        currentProcessIndex = 0;

        // Update UI states
        btnScan.className = 'btn btn-danger';
        btnScan.querySelector('span').innerText = 'Остановить';
        btnScan.querySelector('svg').innerHTML = '<rect x="4" y="4" width="16" height="16"></rect>';
        btnPause.style.display = 'inline-flex';
        btnPause.querySelector('span').innerText = 'Приостановить';
        btnPause.querySelector('svg').innerHTML = '<rect x="6" y="4" width="4" height="16"></rect><rect x="14" y="4" width="4" height="16"></rect>';

        progressContainer.style.display = 'block';
        btnExport.disabled = true;

        showToast(`Найдено ${filesToProcess.length} изображений. Начало обработки...`, 'success');

        // Clear results if scanning new folder
        scanResults = [];
        renderTable();

        processNextImage();
    } catch (e) {
        showToast(e.message, 'danger');
    }
}

function stopScan() {
    isScanning = false;
    isPaused = false;
    btnScan.className = 'btn btn-primary';
    btnScan.querySelector('span').innerText = 'Сканировать';
    btnScan.querySelector('svg').innerHTML = '<polygon points="5 3 19 12 5 21 5 3"></polygon>';
    btnPause.style.display = 'none';
    progressContainer.style.display = 'none';

    if (scanResults.length > 0) {
        btnExport.disabled = false;
    }
    showToast('Сканирование остановлено', 'warning');
}

function togglePause() {
    if (!isScanning) return;

    if (isPaused) {
        isPaused = false;
        btnPause.querySelector('span').innerText = 'Приостановить';
        btnPause.querySelector('svg').innerHTML = '<rect x="6" y="4" width="4" height="16"></rect><rect x="14" y="4" width="4" height="16"></rect>';
        showToast('Продолжение работы...', 'success');
        processNextImage();
    } else {
        isPaused = true;
        btnPause.querySelector('span').innerText = 'Продолжить';
        btnPause.querySelector('svg').innerHTML = '<polygon points="5 3 19 12 5 21 5 3"></polygon>';
        showToast('Обработка на паузе', 'warning');
    }
}

async function processNextImage() {
    if (!isScanning || isPaused) return;

    if (currentProcessIndex >= filesToProcess.length) {
        // Scan completed
        showToast('Обработка всей папки завершена!', 'success');
        stopScan();
        return;
    }

    const file = filesToProcess[currentProcessIndex];
    updateProgressBar(currentProcessIndex + 1, filesToProcess.length);

    // Create entry in table as loading
    const rowIndex = scanResults.length;
    const tempRow = {
        filename: file.filename,
        image_path: file.image_path,
        name: '...',
        article: 'Загрузка...',
        size: '...',
        color: '...',
        gtin: '...',
        kiz: '...',
        status: 'processing',
        error_message: ''
    };
    scanResults.push(tempRow);
    appendTableRow(tempRow, rowIndex);

    try {
        const res = await fetch('/api/process-image', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ image_path: file.image_path })
        });

        const data = await res.json();

        // Update model row
        scanResults[rowIndex] = {
            filename: data.filename,
            image_path: data.image_path,
            name: data.name,
            article: data.article,
            size: data.size,
            color: data.color,
            gtin: data.gtin,
            kiz: data.kiz,
            conf_name: data.conf_name,
            conf_article: data.conf_article,
            conf_size: data.conf_size,
            conf_color: data.conf_color,
            status: data.status, // 'success' or 'warning'
            error_message: data.error_message
        };

        // Re-render specific row
        updateTableRowHTML(rowIndex);

    } catch (e) {
        scanResults[rowIndex].status = 'danger';
        scanResults[rowIndex].article = 'Ошибка';
        scanResults[rowIndex].error_message = e.message || 'Ошибка обработки';
        updateTableRowHTML(rowIndex);
        showToast(`Ошибка обработки ${file.filename}: ${e.message}`, 'danger');
    }

    currentProcessIndex++;
    // Small delay to allow browser thread to breathe and render
    setTimeout(processNextImage, 200);
}

function updateProgressBar(current, total) {
    const pct = Math.round((current / total) * 100);
    progressText.innerText = `Обработка: ${current} / ${total}`;
    progressPercent.innerText = `${pct}%`;
    progressFill.style.width = `${pct}%`;
}

// RENDERING & INTERACTIVE TABLE
function clearTable() {
    if (isScanning) {
        stopScan();
    }
    scanResults = [];
    filesToProcess = [];
    currentProcessIndex = 0;
    renderTable();
    btnExport.disabled = true;
    showToast('Таблица очищена', 'success');
}

function renderTable() {
    tableBody.innerHTML = '';
    if (scanResults.length === 0) {
        tableBody.innerHTML = `
            <tr class="empty-row">
                <td colspan="10">Таблица пуста. Укажите папку и нажмите кнопку сканирования.</td>
            </tr>
        `;
        return;
    }

    scanResults.forEach((row, idx) => {
        appendTableRow(row, idx);
    });
}

function appendTableRow(row, index) {
    const tr = document.createElement('tr');
    tr.id = `row-${index}`;
    tableBody.appendChild(tr);
    updateTableRowHTML(index);
}

function updateTableRowHTML(index) {
    const tr = document.getElementById(`row-${index}`);
    if (!tr) return;

    const row = scanResults[index];
    const isProcessing = row.status === 'processing';

    // Status Badge HTML
    let statusBadgeHTML = '';
    if (row.status === 'processing') {
        statusBadgeHTML = '<span class="badge-status info">Обработка...</span>';
    } else if (row.status === 'success') {
        statusBadgeHTML = '<span class="badge-status success" title="Data Matrix и текст прочитаны успешно">Готово</span>';
    } else if (row.status === 'warning') {
        statusBadgeHTML = `<span class="badge-status warning" title="${row.error_message || 'Data Matrix или текст не распознаны'}">Внимание</span>`;
    } else {
        statusBadgeHTML = `<span class="badge-status danger" title="${row.error_message || 'Неизвестная ошибка'}">Ошибка</span>`;
    }

    // Thumbnail URL (relative API url to load file contents securely)
    const imgUrl = `/api/image?path=${encodeURIComponent(row.image_path)}`;

    // Build Kiz HTML (replacing ASCII 29 with pill badges)
    const escapedKiz = escapeHtml(row.kiz || '');
    const kizHtml = escapedKiz.replaceAll('\x1d', '<span class="gs-badge" title="Символ Group Separator (ASCII 29)">[GS]</span>');

    tr.innerHTML = `
        <td>${index + 1}</td>
        <td>
            <div class="thumb-cell" onclick="openLightbox('${imgUrl}', '${escapeHtml(row.filename)}')">
                <img src="${imgUrl}" alt="Label" onerror="this.src='data:image/svg+xml;utf8,<svg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 24 24%22 fill=%22none%22 stroke=%22%23646a8a%22 stroke-width=%222%22><rect x=%223%22 y=%223%22 width=%2218%22 height=%2218%22 rx=%222%22/><circle cx=%228.5%22 cy=%228.5%22 r=%221.5%22/><polyline points=%2221 15 16 10 5 21%22/></svg>'">
            </div>
        </td>
        <td class="text-secondary" title="${escapeHtml(row.image_path)}">${escapeHtml(row.filename)}</td>
        <td>
            <input type="text" class="editable-input" value="${escapeHtml(row.name)}" onchange="updateCell(${index}, 'name', this.value)" ${isProcessing ? 'disabled' : ''}>
        </td>
        <td>
            <input type="text" class="editable-input" value="${escapeHtml(row.article)}" onchange="updateCell(${index}, 'article', this.value)" ${isProcessing ? 'disabled' : ''}>
        </td>
        <td>
            <input type="text" class="editable-input" value="${escapeHtml(row.size)}" onchange="updateCell(${index}, 'size', this.value)" ${isProcessing ? 'disabled' : ''}>
        </td>
        <td>
            <input type="text" class="editable-input" value="${escapeHtml(row.color)}" onchange="updateCell(${index}, 'color', this.value)" ${isProcessing ? 'disabled' : ''}>
        </td>
        <td>
            <input type="text" class="editable-input" value="${escapeHtml(row.gtin)}" onchange="updateCell(${index}, 'gtin', this.value)" ${isProcessing ? 'disabled' : ''}>
        </td>
        <td>
            <div contenteditable="${!isProcessing}" class="kiz-cell-content" id="kiz-cell-${index}" onfocus="onKizFocus(${index})" onblur="onKizBlur(${index})">
                ${kizHtml}
            </div>
        </td>
        <td>${statusBadgeHTML}</td>
        <td>
            <div class="row-actions">
                <button class="btn-row-action" title="Перераспознать строку" onclick="reprocessRow(${index})" ${isProcessing ? 'disabled' : ''}>
                    <svg viewBox="0 0 24 24" class="row-action-icon"><polyline points="23 4 23 10 17 10"></polyline><polyline points="1 20 1 14 7 14"></polyline><path d="M3.51 9a9 9 0 0 1 14.85-3.36L23 10M1 14l4.64 4.36A9 9 0 0 0 20.49 15"></path></svg>
                </button>
                <button class="btn-row-action delete" title="Удалить строку" onclick="deleteRow(${index})" ${isProcessing ? 'disabled' : ''}>
                    <svg viewBox="0 0 24 24" class="row-action-icon"><polyline points="3 6 5 6 21 6"></polyline><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"></path></svg>
                </button>
            </div>
        </td>
    `;
}

// INLINE CELL EDITING
function updateCell(index, field, value) {
    if (index >= 0 && index < scanResults.length) {
        scanResults[index][field] = value.trim();
        // If editing manually, mark status as warning (needs check) or success depending on completion
        if (scanResults[index].status !== 'success' && scanResults[index].article && scanResults[index].kiz) {
            scanResults[index].status = 'success';
            updateTableRowHTML(index);
        }
    }
}

// KIZ Focus/Blur formatting logic
function onKizFocus(index) {
    const cell = document.getElementById(`kiz-cell-${index}`);
    if (!cell) return;
    const rawVal = scanResults[index].kiz || '';
    // Show Group Separator explicitly as text "[GS]" for easy visual editing
    cell.innerText = rawVal.replaceAll('\x1d', '[GS]');
}

function onKizBlur(index) {
    const cell = document.getElementById(`kiz-cell-${index}`);
    if (!cell) return;
    const userText = cell.innerText;
    // Map text "[GS]" back to actual ASCII 29 control byte
    const rawVal = userText.replaceAll('[GS]', '\x1d').trim();
    scanResults[index].kiz = rawVal;

    // Auto-update GTIN if GTIN is empty and user edited KIZ
    if (!scanResults[index].gtin) {
        const gtinMatch = rawVal.match(/01(\d{14})/);
        if (gtinMatch) {
            scanResults[index].gtin = gtinMatch[1];
        }
    }

    // Re-render HTML with visual badge
    updateTableRowHTML(index);
}

// ACTIONS
async function reprocessRow(index) {
    if (index < 0 || index >= scanResults.length) return;
    const row = scanResults[index];

    // Set status to loading
    row.status = 'processing';
    row.name = '...';
    row.article = 'Загрузка...';
    row.size = '...';
    row.color = '...';
    row.gtin = '...';
    row.kiz = '...';
    updateTableRowHTML(index);

    try {
        const res = await fetch('/api/process-image', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ image_path: row.image_path })
        });
        const data = await res.json();

        scanResults[index] = {
            filename: data.filename,
            image_path: data.image_path,
            name: data.name,
            article: data.article,
            size: data.size,
            color: data.color,
            gtin: data.gtin,
            kiz: data.kiz,
            conf_name: data.conf_name,
            conf_article: data.conf_article,
            conf_size: data.conf_size,
            conf_color: data.conf_color,
            status: data.status,
            error_message: data.error_message
        };
        showToast(`Строка ${index + 1} успешно перераспознана`, 'success');
    } catch (e) {
        row.status = 'danger';
        row.article = 'Ошибка';
        row.error_message = e.message || 'Ошибка перераспознавания';
        showToast(`Ошибка: ${e.message}`, 'danger');
    } finally {
        updateTableRowHTML(index);
    }
}

function deleteRow(index) {
    if (index >= 0 && index < scanResults.length) {
        scanResults.splice(index, 1);
        renderTable();
        if (scanResults.length === 0) {
            btnExport.disabled = true;
        }
        showToast('Строка удалена', 'warning');
    }
}

// EXPORT TO EXCEL
async function exportToExcel() {
    if (scanResults.length === 0) return;

    const folder = folderPathInput.value.trim();
    btnExport.disabled = true;
    const oldText = btnExport.querySelector('span').innerText;
    btnExport.querySelector('span').innerText = 'Экспорт...';

    try {
        const res = await fetch('/api/save-excel', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                rows: scanResults.map(r => ({
                    filename: r.filename,
                    name: r.name,
                    article: r.article,
                    size: r.size,
                    color: r.color,
                    gtin: r.gtin,
                    kiz: r.kiz,
                    conf_name: r.conf_name,
                    conf_article: r.conf_article,
                    conf_size: r.conf_size,
                    conf_color: r.conf_color
                })),
                folder_path: folder
            })
        });

        if (!res.ok) {
            const err = await res.json();
            throw new Error(err.detail || 'Не удалось сохранить Excel');
        }

        const data = await res.json();
        showToast(`Таблица успешно сохранена в файл: ${data.filepath}`, 'success');
    } catch (e) {
        showToast(`Ошибка экспорта: ${e.message}`, 'danger');
    } finally {
        btnExport.disabled = false;
        btnExport.querySelector('span').innerText = oldText;
    }
}

// UTILS
function escapeHtml(str) {
    if (!str) return '';
    return str
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#039;");
}

function showToast(message, type = 'info') {
    const container = document.getElementById('toast-container');
    const toast = document.createElement('div');
    toast.className = `toast ${type}`;
    toast.innerHTML = `
        <span>${message}</span>
        <button class="toast-close" onclick="this.parentElement.remove()">&times;</button>
    `;
    container.appendChild(toast);

    // Auto-remove toast after 5 seconds
    setTimeout(() => {
        if (toast.parentElement) {
            toast.remove();
        }
    }, 6000);
}

function openLightbox(url, title) {
    imageModal.style.display = "block";
    modalImg.src = url;
    modalCaption.innerText = title;
}
