document.addEventListener('DOMContentLoaded', () => {
    // UI Elements
    const dropzone = document.getElementById('dropzone');
    const fileInput = document.getElementById('file-input');
    const imageWrapper = document.getElementById('image-wrapper');
    const documentImg = document.getElementById('document-img');
    const overlayLayer = document.getElementById('overlay-layer');
    const canvasLoader = document.getElementById('canvas-loader');
    const loaderText = document.getElementById('loader-text');
    const canvasToolbar = document.getElementById('canvas-toolbar');
    const lineCountBadge = document.getElementById('line-count-badge');
    
    const textEditor = document.getElementById('text-editor');
    const linesList = document.getElementById('lines-list');
    const statWords = document.getElementById('stat-words');
    const statChars = document.getElementById('stat-chars');
    const statTime = document.getElementById('stat-time');
    
    const sampleSelect = document.getElementById('sample-select');
    const deviceName = document.getElementById('device-name');
    const modelName = document.getElementById('model-name');
    
    const btnCopy = document.getElementById('btn-copy');
    const btnExport = document.getElementById('btn-export');
    const btnClear = document.getElementById('btn-clear');
    const btnResegment = document.getElementById('btn-resegment');
    const btnCropMode = document.getElementById('btn-crop-mode');
    
    // Page Navigator UI
    const pageControls = document.getElementById('page-controls');
    const btnPrevPage = document.getElementById('btn-prev-page');
    const btnNextPage = document.getElementById('btn-next-page');
    const pageIndicator = document.getElementById('page-indicator');
    
    // Summarization UI
    const tabSummaryBtn = document.getElementById('tab-summary-btn');
    const summaryScopeWrapper = document.getElementById('summary-scope-wrapper');
    const summaryScope = document.getElementById('summary-scope');
    const summaryMode = document.getElementById('summary-mode');
    const summaryLength = document.getElementById('summary-length');
    const btnSummarize = document.getElementById('btn-summarize');
    const summaryTextBox = document.getElementById('summary-text-box');
    const summaryStatsFooter = document.getElementById('summary-stats-footer');
    const sumOriginalWords = document.getElementById('sum-original-words');
    const sumSummaryWords = document.getElementById('sum-summary-words');
    const sumRatio = document.getElementById('sum-ratio');
    const sumCachedBadge = document.getElementById('sum-cached-badge');

    // State variables
    let currentImageFile = null;
    let currentImageBlob = null;
    let lineData = [];
    let isCropMode = false;
    let cropStart = null;
    const cropBox = document.getElementById('crop-box');

    // Multi-page State
    let jobId = null;
    let isMultiPage = false;
    let jobPages = [];
    let currentPageIndex = 0;
    let jobPollInterval = null;

    // Fetch System & Model Status with auto-polling while loading
    let statusInterval = null;

    async function checkStatus() {
        try {
            const res = await fetch('/api/status');
            const data = await res.json();
            
            if (data.status === 'initializing') {
                deviceName.textContent = 'Initializing...';
                modelName.textContent = 'Loading Weights...';
                if (!statusInterval) {
                    statusInterval = setInterval(checkStatus, 3000);
                }
            } else if (data.status === 'ready') {
                deviceName.textContent = data.device || 'CPU';
                modelName.textContent = data.is_fine_tuned ? 'Fine-Tuned TrOCR' : 'TrOCR Base';
                if (statusInterval) {
                    clearInterval(statusInterval);
                    statusInterval = null;
                }
            } else {
                deviceName.textContent = 'Error';
                modelName.textContent = 'Load Failed';
                modelName.title = data.error || 'Unknown error. Check the server terminal.';
                if (data.error) {
                    console.error('[TrOCR] Model failed to load:', data.error);
                }
                if (statusInterval) {
                    clearInterval(statusInterval);
                    statusInterval = null;
                }
            }
        } catch (e) {
            deviceName.textContent = 'Offline';
            modelName.textContent = 'Server Offline';
        }
    }
    checkStatus();

    // Wait until the backend reports the OCR model as ready, invoking
    // onUpdate(message) periodically so the UI can show progress instead of
    // just erroring out while the model is still loading its weights.
    async function waitForModelReady(onUpdate, options = {}) {
        const maxWaitMs = options.maxWaitMs || 5 * 60 * 1000; // 5 minute ceiling
        const pollMs = options.pollMs || 2000;
        const startTime = Date.now();

        while (true) {
            let status = 'error';
            let errorDetail = null;
            try {
                const res = await fetch('/api/status');
                const data = await res.json();
                status = data.status;
                errorDetail = data.error;
            } catch (e) {
                status = 'offline';
            }

            if (status === 'ready') {
                return true;
            }

            if (status === 'error') {
                throw new Error(errorDetail || 'The model failed to load. Check the server terminal for details.');
            }

            if (Date.now() - startTime > maxWaitMs) {
                throw new Error('The model is taking longer than usual to load. Please wait a bit and try again.');
            }

            if (onUpdate) {
                const secondsWaited = Math.round((Date.now() - startTime) / 1000);
                onUpdate(status === 'offline'
                    ? `Connecting to server... (${secondsWaited}s)`
                    : `Loading the handwriting recognition model, this can take a minute on first run... (${secondsWaited}s)`);
            }

            await new Promise(r => setTimeout(r, pollMs));
        }
    }

    // Wraps fetch() for OCR endpoints: waits for the model to finish loading
    // before sending the request, and if a 503 ("still initializing") slips
    // through anyway, quietly waits and retries instead of showing an error.
    async function fetchWithModelWarmup(url, fetchOptions, onUpdate) {
        await waitForModelReady(onUpdate);

        let res = await fetch(url, fetchOptions);

        let attempts = 0;
        while (res.status === 503 && attempts < 5) {
            attempts++;
            if (onUpdate) onUpdate('Model briefly unavailable, retrying...');
            await new Promise(r => setTimeout(r, 2000));
            await waitForModelReady(onUpdate);
            res = await fetch(url, fetchOptions);
        }

        return res;
    }

    // Fetch Sample Images List
    async function loadSamples() {
        try {
            const res = await fetch('/api/samples');
            const data = await res.json();
            if (data.samples && data.samples.length > 0) {
                data.samples.forEach(s => {
                    const opt = document.createElement('option');
                    opt.value = s;
                    opt.textContent = s.replace('sample_', '').replace('.png', '').replace(/_/g, ' ');
                    sampleSelect.appendChild(opt);
                });
            }
        } catch (e) {
            console.error('Error loading samples:', e);
        }
    }
    loadSamples();

    // Sample Selection Event
    sampleSelect.addEventListener('change', async (e) => {
        const val = e.target.value;
        if (!val) return;
        
        loaderText.textContent = 'Loading sample image...';
        canvasLoader.style.display = 'flex';
        
        try {
            const res = await fetch(`/api/samples/${val}`);
            const blob = await res.blob();
            currentImageBlob = blob;
            currentImageFile = new File([blob], val, { type: blob.type });
            isMultiPage = false;
            jobId = null;
            pageControls.style.display = 'none';
            summaryScopeWrapper.style.display = 'none';
            displayAndProcessImage(blob);
        } catch (err) {
            alert('Failed to load sample image.');
            canvasLoader.style.display = 'none';
        }
    });

    // Drag & Drop Listeners
    dropzone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropzone.classList.add('dragover');
    });

    dropzone.addEventListener('dragleave', () => {
        dropzone.classList.remove('dragover');
    });

    dropzone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropzone.classList.remove('dragover');
        if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
            handleFiles(e.dataTransfer.files);
        }
    });

    fileInput.addEventListener('change', (e) => {
        if (e.target.files && e.target.files.length > 0) {
            handleFiles(e.target.files);
        }
    });

    function handleFiles(files) {
        if (files.length === 1) {
            const file = files[0];
            if (file.type === 'application/pdf' || file.name.toLowerCase().endsWith('.pdf')) {
                isMultiPage = true;
                processPDFOCR(file);
            } else if (file.type.startsWith('image/')) {
                isMultiPage = false;
                jobId = null;
                pageControls.style.display = 'none';
                summaryScopeWrapper.style.display = 'none';
                currentImageFile = file;
                currentImageBlob = file;
                displayAndProcessImage(file);
            } else {
                alert('Please select a valid image or PDF file.');
            }
        } else {
            // Multi-image batch upload
            isMultiPage = true;
            const allImages = Array.from(files).every(f => f.type.startsWith('image/'));
            if (!allImages) {
                alert('All uploaded files in a batch must be image files.');
                return;
            }
            processBatchOCR(files);
        }
    }

    function displayAndProcessImage(blob) {
        const url = URL.createObjectURL(blob);
        documentImg.onload = () => {
            dropzone.style.display = 'none';
            imageWrapper.style.display = 'inline-block';
            canvasToolbar.style.display = 'flex';
            processDocumentOCR(currentImageFile);
        };
        documentImg.src = url;
    }

    // Process Document via API (Single Image Flow)
    async function processDocumentOCR(file) {
        canvasLoader.style.display = 'flex';
        loaderText.textContent = 'Preparing...';
        overlayLayer.innerHTML = '';
        linesList.innerHTML = '';
        textEditor.value = '';

        const formData = new FormData();
        formData.append('file', file);

        try {
            const res = await fetchWithModelWarmup('/api/ocr/document', {
                method: 'POST',
                body: formData
            }, (msg) => { loaderText.textContent = msg; });
            loaderText.textContent = 'Segmenting Lines & Running TrOCR...';

            if (!res.ok) {
                const errData = await res.json().catch(() => ({ detail: 'API Error' }));
                throw new Error(errData.detail || 'API Error');
            }

            const data = await res.json();
            lineData = data.lines || [];

            textEditor.value = data.full_text || '';
            statWords.textContent = data.total_words || 0;
            statChars.textContent = data.total_chars || 0;
            statTime.textContent = `${data.processing_time || 0}s`;
            lineCountBadge.textContent = `${data.line_count || 0} Lines Detected`;

            renderBoundingBoxes(lineData);
            renderLinesList(lineData);

        } catch (err) {
            alert('Notice: ' + err.message);
        } finally {
            canvasLoader.style.display = 'none';
        }
    }

    // ==================== MULTI-PAGE & PDF FLOWS ====================

    async function processPDFOCR(file) {
        canvasLoader.style.display = 'flex';
        loaderText.textContent = 'Preparing...';
        overlayLayer.innerHTML = '';
        linesList.innerHTML = '';
        textEditor.value = '';
        
        const formData = new FormData();
        formData.append('file', file);

        try {
            const res = await fetchWithModelWarmup('/api/ocr/pdf', {
                method: 'POST',
                body: formData
            }, (msg) => { loaderText.textContent = msg; });
            loaderText.textContent = 'Uploading PDF & Creating OCR Job...';
            if (!res.ok) {
                const errData = await res.json().catch(() => ({ detail: 'PDF Upload Error' }));
                throw new Error(errData.detail || 'PDF Ingestion Error');
            }
            const data = await res.json();
            pollJob(data.job_id);
        } catch (err) {
            alert('Error: ' + err.message);
            canvasLoader.style.display = 'none';
        }
    }

    async function processBatchOCR(files) {
        canvasLoader.style.display = 'flex';
        loaderText.textContent = 'Preparing...';
        overlayLayer.innerHTML = '';
        linesList.innerHTML = '';
        textEditor.value = '';
        
        const formData = new FormData();
        for (let i = 0; i < files.length; i++) {
            formData.append('files', files[i]);
        }

        try {
            const res = await fetchWithModelWarmup('/api/ocr/batch', {
                method: 'POST',
                body: formData
            }, (msg) => { loaderText.textContent = msg; });
            loaderText.textContent = 'Uploading images & Creating Batch OCR Job...';
            if (!res.ok) {
                const errData = await res.json().catch(() => ({ detail: 'Batch Upload Error' }));
                throw new Error(errData.detail || 'Batch Ingestion Error');
            }
            const data = await res.json();
            pollJob(data.job_id);
        } catch (err) {
            alert('Error: ' + err.message);
            canvasLoader.style.display = 'none';
        }
    }

    function pollJob(job_id) {
        jobId = job_id;
        if (jobPollInterval) clearInterval(jobPollInterval);
        
        jobPollInterval = setInterval(async () => {
            try {
                const res = await fetch(`/api/jobs/${job_id}`);
                if (!res.ok) throw new Error('Polling status request failed');
                const data = await res.json();
                
                if (data.status === 'pending' || data.status === 'processing') {
                    loaderText.textContent = `Processing document: ${data.progress}...`;
                } else if (data.status === 'completed') {
                    clearInterval(jobPollInterval);
                    jobPollInterval = null;
                    displayJobResults(data.result);
                } else if (data.status === 'failed') {
                    clearInterval(jobPollInterval);
                    jobPollInterval = null;
                    alert('Job processing failed: ' + data.error);
                    canvasLoader.style.display = 'none';
                }
            } catch (err) {
                clearInterval(jobPollInterval);
                jobPollInterval = null;
                alert('Connection polling error: ' + err.message);
                canvasLoader.style.display = 'none';
            }
        }, 1500);
    }

    function displayJobResults(result) {
        jobPages = result.pages || [];
        currentPageIndex = 0;
        
        // Open Canvas Viewport
        dropzone.style.display = 'none';
        imageWrapper.style.display = 'inline-block';
        canvasToolbar.style.display = 'flex';
        pageControls.style.display = 'flex';
        summaryScopeWrapper.style.display = 'flex';
        
        // Display full output stats
        textEditor.value = result.full_text || '';
        statWords.textContent = result.total_words || 0;
        statChars.textContent = result.total_chars || 0;
        statTime.textContent = `${result.processing_time || 0}s`;

        renderCurrentPage();
        canvasLoader.style.display = 'none';
    }

    function renderCurrentPage() {
        if (!isMultiPage || jobPages.length === 0) return;
        
        const pageData = jobPages[currentPageIndex];
        if (!pageData) return;

        // Set document image source to served page endpoint
        documentImg.onload = () => {
            // Virtualized lazy rendering for bounds and list
            renderBoundingBoxes(pageData.lines || []);
            renderLinesList(pageData.lines || []);
        };
        documentImg.src = `/api/jobs/${jobId}/pages/${currentPageIndex}`;
        
        // Update labels
        lineCountBadge.textContent = `${pageData.line_count || 0} Lines Detected`;
        pageIndicator.textContent = `Page ${currentPageIndex + 1} of ${jobPages.length}`;
    }

    // Page Switching Actions
    btnPrevPage.addEventListener('click', () => {
        if (currentPageIndex > 0) {
            currentPageIndex--;
            renderCurrentPage();
        }
    });

    btnNextPage.addEventListener('click', () => {
        if (currentPageIndex < jobPages.length - 1) {
            currentPageIndex++;
            renderCurrentPage();
        }
    });

    // ==================== RENDERING UTILITIES ====================

    // Render Bounding Boxes on Overlay
    function renderBoundingBoxes(items) {
        overlayLayer.innerHTML = '';
        const imgNaturalW = documentImg.naturalWidth;
        const imgNaturalH = documentImg.naturalHeight;
        const imgClientW = documentImg.clientWidth;
        const imgClientH = documentImg.clientHeight;

        if (!imgNaturalW || !imgNaturalH) return;

        const scaleX = imgClientW / imgNaturalW;
        const scaleY = imgClientH / imgNaturalH;

        items.forEach((item) => {
            const b = item.box;
            const boxDiv = document.createElement('div');
            boxDiv.className = 'line-box';
            boxDiv.style.left = `${b.x * scaleX}px`;
            boxDiv.style.top = `${b.y * scaleY}px`;
            boxDiv.style.width = `${b.w * scaleX}px`;
            boxDiv.style.height = `${b.h * scaleY}px`;

            const numSpan = document.createElement('span');
            numSpan.className = 'box-num';
            numSpan.textContent = item.id + 1;
            boxDiv.appendChild(numSpan);

            boxDiv.addEventListener('click', () => {
                highlightLine(item.id);
            });

            overlayLayer.appendChild(boxDiv);
        });
    }

    // ==================== ACCURACY FEEDBACK / TRAINING DATA ====================

    const datasetCount = document.getElementById('dataset-count');

    async function loadDatasetStats() {
        try {
            const res = await fetch('/api/correct/stats');
            const data = await res.json();
            if (datasetCount) datasetCount.textContent = data.sample_count ?? 0;
        } catch (e) { /* non-critical */ }
    }
    loadDatasetStats();

    // Crops the exact line region (using its detected box, in original-image
    // pixel coordinates) out of the currently displayed page image.
    function cropLineFromDocumentImage(box) {
        return new Promise((resolve, reject) => {
            try {
                const canvas = document.createElement('canvas');
                canvas.width = box.w;
                canvas.height = box.h;
                const ctx = canvas.getContext('2d');
                ctx.drawImage(documentImg, box.x, box.y, box.w, box.h, 0, 0, box.w, box.h);
                canvas.toBlob((blob) => {
                    if (blob) resolve(blob); else reject(new Error('Failed to crop line image.'));
                }, 'image/png');
            } catch (err) {
                reject(err);
            }
        });
    }

    async function saveCorrection(box, correctedText, statusEl) {
        if (!correctedText || !correctedText.trim()) {
            statusEl.textContent = 'Enter the correct text first.';
            return;
        }
        statusEl.textContent = 'Saving...';
        try {
            const blob = await cropLineFromDocumentImage(box);
            const formData = new FormData();
            formData.append('file', blob, 'line.png');
            formData.append('text', correctedText.trim());
            const res = await fetch('/api/correct', { method: 'POST', body: formData });
            if (!res.ok) {
                const errData = await res.json().catch(() => ({ detail: 'Save failed' }));
                throw new Error(errData.detail || 'Save failed');
            }
            const data = await res.json();
            statusEl.textContent = '✓ Saved for training';
            if (datasetCount) datasetCount.textContent = data.sample_count ?? '';
        } catch (err) {
            statusEl.textContent = 'Error: ' + err.message;
        }
    }

    // Render Right Panel Line Inspection List
    function renderLinesList(items) {
        linesList.innerHTML = '';
        if (items.length === 0) {
            linesList.innerHTML = '<p class="empty-state">No text lines detected.</p>';
            return;
        }

        // Virtualized / chunked insertion using requestAnimationFrame for performance
        const fragment = document.createDocumentFragment();
        items.forEach((item) => {
            const lineDiv = document.createElement('div');
            lineDiv.className = 'line-item';
            lineDiv.dataset.id = item.id;

            lineDiv.innerHTML = `
                <div class="line-header">
                    <span>Line #${item.id + 1}</span>
                    <span>X: ${item.box.x}, Y: ${item.box.y}</span>
                </div>
                <textarea class="line-text-edit" rows="1">${escapeHtml(item.text)}</textarea>
                <div class="line-correction-row">
                    <button type="button" class="btn btn-secondary btn-xs btn-save-correction">💾 Save Correction</button>
                    <span class="correction-status"></span>
                </div>
            `;

            const textArea = lineDiv.querySelector('.line-text-edit');
            const saveBtn = lineDiv.querySelector('.btn-save-correction');
            const statusEl = lineDiv.querySelector('.correction-status');

            textArea.addEventListener('click', (e) => e.stopPropagation());
            textArea.addEventListener('focus', () => highlightLine(item.id));

            saveBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                saveCorrection(item.box, textArea.value, statusEl);
            });

            lineDiv.addEventListener('click', () => {
                highlightLine(item.id);
            });

            fragment.appendChild(lineDiv);
        });
        
        requestAnimationFrame(() => {
            linesList.appendChild(fragment);
        });
    }

    function highlightLine(id) {
        // Remove existing active states
        document.querySelectorAll('.line-box').forEach(b => b.classList.remove('active'));
        document.querySelectorAll('.line-item').forEach(i => i.classList.remove('active'));

        // Highlight box
        const boxes = document.querySelectorAll('.line-box');
        if (boxes[id]) boxes[id].classList.add('active');

        // Highlight list item
        const item = document.querySelector(`.line-item[data-id="${id}"]`);
        if (item) {
            item.classList.add('active');
            item.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        }
    }

    // ==================== SUMMARIZATION PANEL FUNCTIONALITY ====================

    btnSummarize.addEventListener('click', async () => {
        const mode = summaryMode.value;
        const length = summaryLength.value;
        
        let payload = { mode: mode, summary_length: length };
        
        if (isMultiPage && jobId) {
            const scope = summaryScope.value;
            if (scope === 'page') {
                const pageText = jobPages[currentPageIndex] ? jobPages[currentPageIndex].full_text : '';
                if (!pageText.trim()) {
                    alert('No text detected on the current page to summarize.');
                    return;
                }
                payload.full_text = pageText;
            } else {
                payload.job_id = jobId;
            }
        } else {
            const text = textEditor.value;
            if (!text.trim()) {
                alert('No transcribed text available to summarize.');
                return;
            }
            payload.full_text = text;
        }

        summaryTextBox.value = 'Analyzing document and generating summary...';
        summaryStatsFooter.style.display = 'none';

        try {
            const res = await fetch('/api/summarize', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(payload)
            });

            if (!res.ok) {
                const errData = await res.json().catch(() => ({ detail: 'Failed to summarize' }));
                throw new Error(errData.detail || 'Summarization Request Failed');
            }

            const data = await res.json();
            
            // For multi-page job scopes, display document summary or retrieve index page summary
            if (isMultiPage && jobId && summaryScope.value === 'page' && data.document_summary) {
                summaryTextBox.value = data.document_summary;
            } else if (isMultiPage && jobId && summaryScope.value === 'document') {
                summaryTextBox.value = data.document_summary;
            } else {
                summaryTextBox.value = data.document_summary;
            }

            sumOriginalWords.textContent = data.original_words || 0;
            sumSummaryWords.textContent = data.summary_words || 0;
            
            const compressionPct = data.original_words ? Math.max(0, Math.round((1 - data.compression_ratio) * 100)) : 0;
            sumRatio.textContent = `${compressionPct}% smaller`;
            sumCachedBadge.style.display = data.cached ? 'inline-block' : 'none';
            
            summaryStatsFooter.style.display = 'flex';
        } catch (err) {
            summaryTextBox.value = 'Failed to generate summary: ' + err.message;
        }
    });

    // ==================== GENERAL TAB CONTROL ====================

    document.querySelectorAll('.tab-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
            document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
            btn.classList.add('active');
            const tabId = `tab-${btn.dataset.tab}`;
            document.getElementById(tabId).classList.add('active');
        });
    });

    // Copy to Clipboard
    btnCopy.addEventListener('click', () => {
        if (!textEditor.value) return;
        navigator.clipboard.writeText(textEditor.value);
        const orig = btnCopy.textContent;
        btnCopy.textContent = '✅ Copied!';
        setTimeout(() => btnCopy.textContent = orig, 2000);
    });

    // Export .TXT
    btnExport.addEventListener('click', () => {
        if (!textEditor.value) return;
        const blob = new Blob([textEditor.value], { type: 'text/plain;charset=utf-8' });
        const a = document.createElement('a');
        a.href = URL.createObjectURL(blob);
        a.download = 'TrOCR_Recognized_Text.txt';
        a.click();
    });

    // Clear Canvas & Reset
    btnClear.addEventListener('click', () => {
        dropzone.style.display = 'block';
        imageWrapper.style.display = 'none';
        canvasToolbar.style.display = 'none';
        pageControls.style.display = 'none';
        summaryScopeWrapper.style.display = 'none';
        
        textEditor.value = '';
        linesList.innerHTML = '<p class="empty-state">No lines processed yet.</p>';
        statWords.textContent = '0';
        statChars.textContent = '0';
        statTime.textContent = '0.0s';
        lineCountBadge.textContent = '0 Lines Detected';
        fileInput.value = '';
        sampleSelect.value = '';
        
        summaryTextBox.value = '';
        summaryStatsFooter.style.display = 'none';
        
        jobId = null;
        isMultiPage = false;
        jobPages = [];
        currentPageIndex = 0;
        if (jobPollInterval) {
            clearInterval(jobPollInterval);
            jobPollInterval = null;
        }
    });

    btnResegment.addEventListener('click', () => {
        if (isMultiPage) {
            alert('Re-segmenting multi-page/PDF jobs is not supported locally. Please re-upload the file.');
        } else if (currentImageFile) {
            processDocumentOCR(currentImageFile);
        }
    });

    window.addEventListener('resize', () => {
        if (!isMultiPage && lineData.length > 0) renderBoundingBoxes(lineData);
        if (isMultiPage && jobPages.length > 0 && jobPages[currentPageIndex]) {
            renderBoundingBoxes(jobPages[currentPageIndex].lines || []);
        }
    });

    // Manual Crop Drag-and-Select Functionality
    btnCropMode.addEventListener('click', () => {
        isCropMode = !isCropMode;
        btnCropMode.classList.toggle('active', isCropMode);
        if (isCropMode) {
            btnCropMode.textContent = '❌ Cancel Crop';
            imageWrapper.style.cursor = 'crosshair';
            overlayLayer.style.pointerEvents = 'none';
        } else {
            btnCropMode.textContent = '✂️ Manual Crop';
            imageWrapper.style.cursor = 'default';
            overlayLayer.style.pointerEvents = 'auto';
            cropBox.style.display = 'none';
        }
    });

    imageWrapper.addEventListener('mousedown', (e) => {
        if (!isCropMode) return;
        const rect = documentImg.getBoundingClientRect();
        cropStart = {
            x: e.clientX - rect.left,
            y: e.clientY - rect.top
        };
        cropBox.style.left = `${cropStart.x}px`;
        cropBox.style.top = `${cropStart.y}px`;
        cropBox.style.width = '0px';
        cropBox.style.height = '0px';
        cropBox.style.display = 'block';
    });

    imageWrapper.addEventListener('mousemove', (e) => {
        if (!isCropMode || !cropStart) return;
        const rect = documentImg.getBoundingClientRect();
        const currentX = Math.min(Math.max(0, e.clientX - rect.left), rect.width);
        const currentY = Math.min(Math.max(0, e.clientY - rect.top), rect.height);

        const x = Math.min(cropStart.x, currentX);
        const y = Math.min(cropStart.y, currentY);
        const w = Math.abs(currentX - cropStart.x);
        const h = Math.abs(currentY - cropStart.y);

        cropBox.style.left = `${x}px`;
        cropBox.style.top = `${y}px`;
        cropBox.style.width = `${w}px`;
        cropBox.style.height = `${h}px`;
    });

    imageWrapper.addEventListener('mouseup', async (e) => {
        if (!isCropMode || !cropStart) return;
        const rect = documentImg.getBoundingClientRect();
        const currentX = Math.min(Math.max(0, e.clientX - rect.left), rect.width);
        const currentY = Math.min(Math.max(0, e.clientY - rect.top), rect.height);

        const cropX = Math.min(cropStart.x, currentX);
        const cropY = Math.min(cropStart.y, currentY);
        const cropW = Math.abs(currentX - cropStart.x);
        const cropH = Math.abs(currentY - cropStart.y);

        cropStart = null;

        if (cropW < 10 || cropH < 10) {
            cropBox.style.display = 'none';
            return;
        }

        // Convert DOM crop box coordinates to original image coordinates
        const scaleX = documentImg.naturalWidth / rect.width;
        const scaleY = documentImg.naturalHeight / rect.height;

        const origX = Math.round(cropX * scaleX);
        const origY = Math.round(cropY * scaleY);
        const origW = Math.round(cropW * scaleX);
        const origH = Math.round(cropH * scaleY);

        // Crop region onto an offscreen canvas and convert to blob
        const canvas = document.createElement('canvas');
        canvas.width = origW;
        canvas.height = origH;
        const ctx = canvas.getContext('2d');
        ctx.drawImage(documentImg, origX, origY, origW, origH, 0, 0, origW, origH);

        canvas.toBlob(async (blob) => {
            if (!blob) return;
            canvasLoader.style.display = 'flex';
            loaderText.textContent = 'Transcribing cropped region...';

            const formData = new FormData();
            formData.append('file', blob, 'crop_region.png');

            try {
                const res = await fetchWithModelWarmup('/api/ocr/line', {
                    method: 'POST',
                    body: formData
                }, (msg) => { loaderText.textContent = msg; });

                if (!res.ok) {
                    const errData = await res.json().catch(() => ({ detail: 'API Error' }));
                    throw new Error(errData.detail || 'API Error');
                }

                const data = await res.json();
                
                // Add cropped region to results
                let targetLinesList = [];
                if (isMultiPage) {
                    targetLinesList = jobPages[currentPageIndex] ? jobPages[currentPageIndex].lines : [];
                } else {
                    targetLinesList = lineData;
                }

                const newId = targetLinesList.length;
                const newLine = {
                    id: newId,
                    box: { x: origX, y: origY, w: origW, h: origH },
                    text: data.text || ''
                };

                targetLinesList.push(newLine);
                
                if (isMultiPage) {
                    jobPages[currentPageIndex].line_count = targetLinesList.length;
                    renderCurrentPage();
                } else {
                    renderBoundingBoxes(lineData);
                    renderLinesList(lineData);
                }

                textEditor.value += (textEditor.value ? '\n' : '') + newLine.text;
                highlightLine(newId);

            } catch (err) {
                alert('Error running OCR on cropped region: ' + err.message);
            } finally {
                canvasLoader.style.display = 'none';
                cropBox.style.display = 'none';
            }
        }, 'image/png');
    });

    function escapeHtml(text) {
        return text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
    }
});
