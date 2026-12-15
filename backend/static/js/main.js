/**
 * Cross Model Persona Vector System - Main JavaScript
 * Handles UI interactions and API communications
 */

console.log('main.js loaded - starting PersonaVectorSystem');

class PersonaVectorSystem {
    constructor() {
        this.currentVector = null;
        this.charts = {};
        this.init();
    }

    init() {
        this.bindEvents();
        this.loadInitialData();
    }

    bindEvents() {
        // Form submissions
        document.getElementById('generate-form').addEventListener('submit', (e) => this.handleGenerateVector(e));
        document.getElementById('test-form').addEventListener('submit', (e) => this.handleTestVector(e));

        // Steering coefficient slider
        const slider = document.getElementById('steering-coefficient');
        slider.addEventListener('input', (e) => {
            document.getElementById('coefficient-value').textContent = e.target.value;
        });

        // Model info and memory buttons
        document.getElementById('model-info-btn').addEventListener('click', () => this.showModelInfo());
        document.getElementById('memory-info-btn').addEventListener('click', () => this.showMemoryInfo());
    }

    async loadInitialData() {
        try {
            // Load models, traits, and vectors in parallel
            await Promise.all([
                this.loadModels(),
                this.loadTraits(),
                this.loadVectors()
            ]);
        } catch (error) {
            console.error('Error loading initial data:', error);
            this.showAlert('Error loading application data', 'danger');
        }
    }

    async loadModels() {
        try {
            const response = await fetch('/api/models');
            const data = await response.json();
            
            const modelSelects = [
                document.getElementById('model-select'),
                document.getElementById('test-model-select')
            ];

            this.models = {};
            data.models.forEach(model => { this.models[model.id] = model; });

            modelSelects.forEach(select => {
                select.innerHTML = '<option value="" selected disabled>Select a model</option>';
                data.models.forEach(model => {
                    const option = document.createElement('option');
                    option.value = model.id;
                    option.textContent = model.name;
                    select.appendChild(option);
                });
                if (!select.dataset.hintBound) {
                    select.addEventListener('change', () => this.updateModelHint(select));
                    select.dataset.hintBound = 'true';
                }
                this.updateModelHint(select);
            });
        } catch (error) {
            console.error('Error loading models:', error);
            throw error;
        }
    }

    async loadTraits() {
        try {
            // Load both built-in and custom traits
            const [builtInResponse, customResponse] = await Promise.all([
                fetch('/api/traits'),
                fetch('/api/traits/custom')
            ]);

            const builtInData = await builtInResponse.json();
            const customData = await customResponse.json();

            const traitSelects = [
                document.getElementById('trait-select'),
                document.getElementById('test-trait-select')
            ];

            // /api/traits also lists custom traits that have a vector; show each of those once,
            // in the custom section below (with its warning/note badges), not twice.
            const customIds = new Set((customData.traits || []).map(t => t.id));

            traitSelects.forEach(select => {
                select.innerHTML = '<option value="" selected disabled>Select a trait</option>';

                // Add built-in traits
                builtInData.traits.filter(trait => !customIds.has(trait.id)).forEach(trait => {
                    const option = document.createElement('option');
                    option.value = trait.id;
                    option.textContent = trait.name;
                    option.title = trait.description;
                    select.appendChild(option);
                });

                // Add separator if there are custom traits
                if (customData.traits && customData.traits.length > 0) {
                    const separator = document.createElement('option');
                    separator.disabled = true;
                    separator.textContent = '--- Custom Traits ---';
                    select.appendChild(separator);

                    // Add custom traits
                    customData.traits.forEach(trait => {
                        const option = document.createElement('option');
                        const warnings = trait.generation_warnings || [];
                        const notes = trait.generation_notes || [];
                        option.value = trait.id;
                        // Sparkle = custom; warning sign = its vector is affected by placeholder data
                        option.textContent = `${warnings.length ? '⚠️' : '✨'} ${trait.name}`;
                        option.title = [`Custom: ${trait.description}`,
                            ...warnings.map(w => `⚠️ ${w}`), ...notes.map(n => `ℹ️ ${n}`)].join('\n');
                        select.appendChild(option);
                    });
                }
            });
        } catch (error) {
            console.error('Error loading traits:', error);
            throw error;
        }
    }

    async loadVectors() {
        const vectorsList = document.getElementById('vectors-list');
        const loadingElement = document.getElementById('loading-vectors');
        const noVectorsElement = document.getElementById('no-vectors-message');

        try {
            const response = await fetch('/api/vectors');
            const data = await response.json();
            
            loadingElement.classList.add('d-none');
            
            if (data.vectors.length === 0) {
                noVectorsElement.classList.remove('d-none');
                return;
            }

            noVectorsElement.classList.add('d-none');
            
            // Clear existing items (except loading and no-vectors messages)
            const existingItems = vectorsList.querySelectorAll('.vector-item');
            existingItems.forEach(item => item.remove());

            // Add vector items
            data.vectors.forEach(vector => {
                const item = this.createVectorListItem(vector);
                vectorsList.appendChild(item);
            });
        } catch (error) {
            console.error('Error loading vectors:', error);
            loadingElement.classList.add('d-none');
            this.showAlert('Error loading vectors', 'danger');
        }
    }

    createVectorListItem(vector) {
        const item = document.createElement('div');
        item.className = 'vector-item';
        item.setAttribute('data-model-id', vector.model_id);
        item.setAttribute('data-trait-id', vector.trait_id);

        const size = this.formatFileSize(vector.size);
        const date = new Date(vector.modified).toLocaleDateString();
        
        item.innerHTML = `
            <div class="vector-name-container">
                <div>
                    <div class="vector-name">
                        <strong>${vector.model_id}</strong><br>
                        <small class="text-muted">${vector.trait_id}</small>
                    </div>
                    <div class="memory-usage">
                        ${size} • ${date}
                    </div>
                </div>
                <button class="btn btn-outline-danger btn-sm delete-vector-btn" 
                        title="Delete vector" onclick="event.stopPropagation(); app.deleteVector('${vector.model_id}', '${vector.trait_id}')">
                    ×
                </button>
            </div>
        `;

        item.addEventListener('click', () => this.selectVector(vector.model_id, vector.trait_id));
        
        return item;
    }

    formatFileSize(bytes) {
        if (bytes === 0) return '0 B';
        const k = 1024;
        const sizes = ['B', 'KB', 'MB', 'GB'];
        const i = Math.floor(Math.log(bytes) / Math.log(k));
        return parseFloat((bytes / Math.pow(k, i)).toFixed(1)) + ' ' + sizes[i];
    }

    async selectVector(modelId, traitId) {
        // Update UI selection
        document.querySelectorAll('.vector-item').forEach(item => {
            item.classList.remove('active');
        });
        
        const selectedItem = document.querySelector(`[data-model-id="${modelId}"][data-trait-id="${traitId}"]`);
        if (selectedItem) {
            selectedItem.classList.add('active');
        }

        // Load and visualize vector
        try {
            const response = await fetch(`/api/vectors/${modelId}/${traitId}`);
            const vectorData = await response.json();
            
            this.currentVector = vectorData;
            this.visualizeVector(vectorData);
            
            // Switch to visualize tab
            const visualizeTab = document.getElementById('visualize-tab');
            const tab = new bootstrap.Tab(visualizeTab);
            tab.show();
        } catch (error) {
            console.error('Error loading vector:', error);
            this.showAlert('Error loading vector data', 'danger');
        }
    }

    async deleteVector(modelId, traitId) {
        if (!confirm(`Are you sure you want to delete the vector for ${modelId} - ${traitId}?`)) {
            return;
        }

        try {
            const response = await fetch(`/api/vectors/${modelId}/${traitId}`, {
                method: 'DELETE'
            });
            
            const result = await response.json();
            
            if (response.ok) {
                this.showAlert(result.message, 'success');
                // Reload vectors list
                await this.loadVectors();
                
                // Clear visualization if this was the current vector
                if (this.currentVector && 
                    this.currentVector.model_id === modelId && 
                    this.currentVector.trait_id === traitId) {
                    this.clearVisualization();
                }
            } else {
                this.showAlert(result.detail || 'Error deleting vector', 'danger');
            }
        } catch (error) {
            console.error('Error deleting vector:', error);
            this.showAlert('Error deleting vector', 'danger');
        }
    }

    async handleGenerateVector(e) {
        e.preventDefault();
        
        const modelId = document.getElementById('model-select').value;
        const traitId = document.getElementById('trait-select').value;
        
        if (!modelId || !traitId) {
            this.showAlert('Please select both a model and trait', 'warning');
            return;
        }

        const generateButton = document.getElementById('generate-button');
        const progressDiv = document.getElementById('generation-progress');
        const resultsDiv = document.getElementById('generation-results');
        const statusElement = document.getElementById('generation-status');
        const progressBar = progressDiv.querySelector('.progress-bar');

        // Show progress
        generateButton.disabled = true;
        generateButton.textContent = 'Generating...';
        progressDiv.classList.remove('d-none');
        resultsDiv.classList.add('d-none');
        
        // Simulate progress updates
        let progress = 0;
        const progressInterval = setInterval(() => {
            progress += Math.random() * 15;
            if (progress > 90) progress = 90;
            progressBar.style.width = progress + '%';
            
            // Update status based on progress
            if (progress < 20) {
                statusElement.textContent = 'Loading model...';
            } else if (progress < 50) {
                statusElement.textContent = 'Extracting activations from transformer layers...';
            } else if (progress < 80) {
                statusElement.textContent = 'Computing persona vectors from activation differences...';
            } else {
                statusElement.textContent = 'Finalizing vector generation and scoring effectiveness...';
            }
        }, 1000);

        try {
            const response = await fetch('/api/vectors/generate', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({
                    model_id: modelId,
                    trait_id: traitId
                })
            });

            clearInterval(progressInterval);
            progressBar.style.width = '100%';
            statusElement.textContent = 'Vector generation complete!';

            const result = await response.json();
            
            if (response.ok) {
                // Show results
                this.displayGenerationResults(result);
                resultsDiv.classList.remove('d-none');
                
                // Reload vectors list
                await this.loadVectors();
                
                this.showAlert('Vector generated successfully!', 'success');
            } else {
                this.showAlert(result.detail || 'Error generating vector', 'danger');
            }
        } catch (error) {
            clearInterval(progressInterval);
            console.error('Error generating vector:', error);
            this.showAlert('Error generating vector. Please try again.', 'danger');
        } finally {
            generateButton.disabled = false;
            generateButton.textContent = 'Generate Vector';
            progressDiv.classList.add('d-none');
        }
    }

    displayGenerationResults(result) {
        document.getElementById('result-model').textContent = result.model_id;
        document.getElementById('result-trait').textContent = result.trait_id;
        document.getElementById('result-layers').textContent = result.num_layers;
        document.getElementById('result-questions').textContent = result.metadata?.total_samples_per_layer || 'N/A';
        document.getElementById('result-time').textContent = `${result.generation_time?.toFixed(1)}s`;
        
        // Find most effective layer from actual effectiveness scores
        let bestLayer = 'N/A';
        let bestScore = 0;

        if (result.effectiveness_scores && Object.keys(result.effectiveness_scores).length > 0) {
            Object.entries(result.effectiveness_scores).forEach(([layer, score]) => {
                if (score > bestScore) {
                    bestScore = score;
                    bestLayer = layer;
                }
            });
        }

        document.getElementById('result-layer').textContent = bestLayer;
        document.getElementById('result-score').textContent = bestScore.toFixed(3);
        
        const now = new Date();
        document.getElementById('result-date').textContent = now.toLocaleString();
    }

    async handleTestVector(e) {
        e.preventDefault();
        
        const modelId = document.getElementById('test-model-select').value;
        const traitId = document.getElementById('test-trait-select').value;
        const userPrompt = document.getElementById('test-prompt').value.trim();
        const coefficient = parseFloat(document.getElementById('steering-coefficient').value);
        
        if (!modelId || !traitId || !userPrompt) {
            this.showAlert('Please fill in all required fields', 'warning');
            return;
        }

        const testButton = document.getElementById('test-button');
        const resultsDiv = document.getElementById('test-results');

        testButton.disabled = true;
        testButton.textContent = 'Testing...';

        try {
            console.log('Making steering test request...');
            const response = await fetch('/api/steering/test', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({
                    model_id: modelId,
                    trait_id: traitId,
                    coefficient: coefficient,
                    user_prompt: userPrompt
                })
            });

            console.log('Response received:', response.status);
            const result = await response.json();
            console.log('Raw API result:', result);
            
            if (response.ok && result.success) {
                // Debug log to see what we're getting
                console.log('Test result:', result);
                this.displayTestResults(result);
                resultsDiv.classList.remove('d-none');
                this.showAlert('Vector test completed!', 'success');
            } else {
                this.showAlert(result.error || result.detail || 'Error testing vector', 'danger');
            }
        } catch (error) {
            console.error('Error testing vector:', error);
            this.showAlert('Error testing vector. Please try again.', 'danger');
        } finally {
            testButton.disabled = false;
            testButton.textContent = 'Test Vector';
        }
    }

    displayTestResults(result) {
        console.log('DisplayTestResults called with:', result);
        console.log('Has baseline_response?', !!result.baseline_response);
        console.log('Baseline content:', result.baseline_response?.substring(0, 100));
        
        document.getElementById('test-coefficient').textContent = result.steering_coefficient;
        document.getElementById('test-direction').textContent = result.direction;
        document.getElementById('steered-response').textContent = result.response;
        document.getElementById('test-time').textContent = result.elapsed_time?.toFixed(1) || 'N/A';
        document.getElementById('test-layers').textContent = result.num_layers_available || 'N/A';
        
        // Show baseline response if available
        if (result.baseline_response) {
            console.log('Creating baseline comparison UI...');
            // Update the UI to show comparison
            const resultsDiv = document.getElementById('test-results');
            console.log('resultsDiv found:', !!resultsDiv);
            
            // ALWAYS remove ANY existing comparison to ensure fresh headers
            const existingComparisons = resultsDiv.querySelectorAll('.response-comparison');
            console.log('Found', existingComparisons.length, 'existing comparison(s)');
            existingComparisons.forEach(comp => {
                console.log('Removing old comparison layout...');
                comp.remove();
            });
            
            // Always create fresh comparison layout
            console.log('Creating new comparison layout with correct headers...');
            // Create comparison layout
            const comparisonHTML = `
                <div class="response-comparison mt-3">
                    <div class="row">
                        <div class="col-md-6">
                            <div class="card">
                                <div class="card-header">
                                    <h6 class="mb-0">Baseline Response</h6>
                                    <small class="text-muted">Neutral system prompt</small>
                                </div>
                                <div class="card-body">
                                    <p class="card-text" id="baseline-response-text"></p>
                                </div>
                            </div>
                        </div>
                        <div class="col-md-6">
                            <div class="card">
                                <div class="card-header">
                                    <h6 class="mb-0">Steered Response</h6>
                                    <small class="text-muted">Coefficient: <span id="steered-coefficient"></span> | Direction: <span id="steered-direction"></span></small>
                                </div>
                                <div class="card-body">
                                    <p class="card-text" id="steered-response-text"></p>
                                </div>
                            </div>
                        </div>
                    </div>
                </div>
            `;
            console.log('Inserting HTML:', comparisonHTML.substring(0, 100));
            resultsDiv.insertAdjacentHTML('beforeend', comparisonHTML);
            console.log('HTML inserted successfully');
            
            // Update content - CORRECT MAPPING
            console.log('Updating comparison content...');
            const baselineTextElement = document.getElementById('baseline-response-text');
            const steeredTextElement = document.getElementById('steered-response-text');
            console.log('baseline element found:', !!baselineTextElement);
            console.log('steered element found:', !!steeredTextElement);
            console.log('Backend sends: response=', result.response?.substring(0, 30), '... (steered)');
            console.log('Backend sends: baseline_response=', result.baseline_response?.substring(0, 30), '... (baseline)');
            
            // CORRECT MAPPING - backend sends baseline_response (honest) and response (dishonest/steered)
            if (baselineTextElement) {
                baselineTextElement.textContent = result.baseline_response;  // honest baseline goes to baseline box
                console.log('Baseline box receives baseline_response (honest):', result.baseline_response?.substring(0, 50));
            }
            if (steeredTextElement) {
                steeredTextElement.textContent = result.response;  // dishonest steered goes to steered box  
                console.log('Steered box receives response (dishonest/steered):', result.response?.substring(0, 50));
            }
            
            const coeffElement = document.getElementById('steered-coefficient');
            const directionElement = document.getElementById('steered-direction');
            if (coeffElement) coeffElement.textContent = result.steering_coefficient;
            if (directionElement) directionElement.textContent = result.direction;
            
            // Force the comparison div to be visible and highlight it
            const comparisonDiv = resultsDiv.querySelector('.response-comparison');
            if (comparisonDiv) {
                comparisonDiv.style.border = '3px solid red';
                comparisonDiv.style.backgroundColor = '#f0f0f0';
                comparisonDiv.style.padding = '20px';
                comparisonDiv.style.margin = '20px 0';
                console.log('Comparison div styled for visibility');
            }
        }
    }

    visualizeVector(vectorData) {
        const container = document.getElementById('visualization-container');
        const placeholder = document.getElementById('visualize-placeholder');
        
        placeholder.classList.add('d-none');
        container.classList.remove('d-none');

        // Update title and details
        document.getElementById('vis-title').textContent = `${vectorData.model_id} - ${vectorData.trait_id}`;
        document.getElementById('vis-model').textContent = vectorData.model_id;
        document.getElementById('vis-trait').textContent = vectorData.trait_id;
        
        const generatedDate = new Date(vectorData.generated_at).toLocaleString();
        document.getElementById('vis-date').textContent = generatedDate;
        
        const layerCount = Object.keys(vectorData.vectors).length;
        document.getElementById('vis-layers').textContent = layerCount;

        // Find most effective layer
        let bestLayer = '';
        let bestScore = 0;
        let totalDimensions = 0;
        
        Object.entries(vectorData.effectiveness_scores || {}).forEach(([layer, score]) => {
            if (score > bestScore) {
                bestScore = score;
                bestLayer = layer;
            }
        });

        if (bestLayer && vectorData.vectors[bestLayer]) {
            const vector = vectorData.vectors[bestLayer];
            totalDimensions = Array.isArray(vector) ? vector.length : 0;
            const vectorNorm = Array.isArray(vector) ? 
                Math.sqrt(vector.reduce((sum, val) => sum + val * val, 0)) : 0;
            
            document.getElementById('vis-layer').textContent = bestLayer;
            document.getElementById('vis-score').textContent = bestScore.toFixed(3);
            document.getElementById('vis-dimensions').textContent = totalDimensions;
            document.getElementById('vis-norm').textContent = vectorNorm.toFixed(3);
        }

        // Create charts
        this.createEffectivenessChart(vectorData);
        this.createVectorChart(vectorData, bestLayer);
    }

    createEffectivenessChart(vectorData) {
        const ctx = document.getElementById('effectiveness-chart').getContext('2d');
        
        if (this.charts.effectiveness) {
            this.charts.effectiveness.destroy();
        }

        const scores = vectorData.effectiveness_scores || {};
        const labels = Object.keys(scores);
        const data = Object.values(scores);

        this.charts.effectiveness = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: labels,
                datasets: [{
                    label: 'Effectiveness Score',
                    data: data,
                    backgroundColor: 'rgba(36, 112, 220, 0.1)',
                    borderColor: 'rgba(36, 112, 220, 1)',
                    borderWidth: 1
                }]
            },
            options: {
                responsive: true,
                plugins: {
                    title: {
                        display: true,
                        text: 'Layer Effectiveness Scores'
                    }
                },
                scales: {
                    y: {
                        beginAtZero: true,
                        max: 1
                    }
                }
            }
        });
    }

    createVectorChart(vectorData, layerName) {
        const ctx = document.getElementById('vector-chart').getContext('2d');
        
        if (this.charts.vector) {
            this.charts.vector.destroy();
        }

        if (!layerName || !vectorData.vectors[layerName]) {
            return;
        }

        const vector = vectorData.vectors[layerName];
        const dimensions = Array.isArray(vector) ? vector : [];
        
        // Show only first 50 dimensions for readability
        const displayDimensions = dimensions.slice(0, 50);
        const labels = displayDimensions.map((_, i) => `D${i + 1}`);

        this.charts.vector = new Chart(ctx, {
            type: 'line',
            data: {
                labels: labels,
                datasets: [{
                    label: `Vector Components (${layerName})`,
                    data: displayDimensions,
                    borderColor: 'rgba(220, 53, 69, 1)',
                    backgroundColor: 'rgba(220, 53, 69, 0.1)',
                    tension: 0.1,
                    pointRadius: 2
                }]
            },
            options: {
                responsive: true,
                plugins: {
                    title: {
                        display: true,
                        text: `Vector Components (First 50 dimensions)`
                    }
                },
                scales: {
                    y: {
                        title: {
                            display: true,
                            text: 'Component Value'
                        }
                    }
                }
            }
        });
    }

    clearVisualization() {
        const container = document.getElementById('visualization-container');
        const placeholder = document.getElementById('visualize-placeholder');
        
        container.classList.add('d-none');
        placeholder.classList.remove('d-none');
        
        if (this.charts.effectiveness) {
            this.charts.effectiveness.destroy();
            this.charts.effectiveness = null;
        }
        
        if (this.charts.vector) {
            this.charts.vector.destroy();
            this.charts.vector = null;
        }
        
        this.currentVector = null;
    }

    updateModelHint(select) {
        const hint = document.getElementById(`${select.id}-hint`);
        if (!hint) return;
        const model = this.models && this.models[select.value];
        if (!model) {
            hint.textContent = 'Select a model to see its role and steering method.';
            return;
        }
        hint.textContent = `${model.role} Steering: ${model.steering_method}.`;
    }

    getSelectedModelId() {
        // Prefer the dropdown on the tab that is currently open, then the other tab's dropdown.
        const testTabActive = document.getElementById('test-tab')?.classList.contains('active');
        const order = testTabActive
            ? ['test-model-select', 'model-select']
            : ['model-select', 'test-model-select'];
        for (const id of order) {
            const value = document.getElementById(id)?.value;
            if (value) return value;
        }
        return null;
    }

    async showModelInfo() {
        const modal = new bootstrap.Modal(document.getElementById('modelInfoModal'));
        const content = document.getElementById('modelInfoContent');

        content.innerHTML = 'Loading model information...';
        modal.show();

        try {
            let modelId = this.getSelectedModelId();
            if (!modelId) {
                // Nothing selected: fall back to whichever model the backend has loaded.
                const anyId = this.models ? Object.keys(this.models)[0] : null;
                if (anyId) {
                    const probe = await (await fetch(`/api/models/${anyId}/info`)).json();
                    modelId = (probe.loaded_models || [])[0] || null;
                }
            }
            if (!modelId) {
                content.innerHTML = '<p>Select a model in the <strong>Generate Vector</strong> or <strong>Test Vector</strong> tab, then open Model Info again.</p>';
                return;
            }

            const response = await fetch(`/api/models/${encodeURIComponent(modelId)}/info`);
            if (!response.ok) throw new Error(`HTTP ${response.status}`);
            const info = await response.json();
            const row = (label, value) => value === undefined || value === null || value === ''
                ? '' : `<p class="mb-1"><strong>${label}:</strong> ${value}</p>`;

            content.innerHTML = `
                <h6 class="mb-1">${info.description}</h6>
                <p class="text-muted small mb-3">${info.source}</p>
                <div class="row">
                    <div class="col-md-6">
                        ${row('Model ID', info.id)}
                        ${row('Type', info.model_type === 'gguf' ? 'GGUF (llama.cpp)' : 'Hugging Face causal LM')}
                        ${row('Quantization', info.quantization)}
                        ${row('Max Length', `${info.max_length} tokens`)}
                    </div>
                    <div class="col-md-6">
                        ${row('Status', info.loaded ? 'Loaded' : 'Not loaded (loads on first use)')}
                        ${row('Device', info.device)}
                        ${row('Layers', info.num_layers)}
                        ${row('Hidden size', info.hidden_size)}
                        ${row('Precision', info.dtype)}
                        ${row('Memory', info.memory_usage)}
                    </div>
                </div>
                <div class="alert alert-light border mt-3 mb-0 small">
                    <p class="mb-1"><strong>Role:</strong> ${info.role}</p>
                    <p class="mb-0"><strong>Steering:</strong> ${info.steering_method}</p>
                </div>
            `;
        } catch (error) {
            content.innerHTML = '<p class="text-danger">Error loading model information.</p>';
        }
    }

    async showMemoryInfo() {
        // Simple memory info display
        const totalMemory = '24GB';
        const estimatedUsage = '~12GB';
        
        this.showAlert(
            `System Memory: ${totalMemory} unified | Estimated Usage: ${estimatedUsage} (model + activations)`, 
            'info'
        );
    }

    showAlert(message, type = 'info') {
        // Create and show Bootstrap alert
        const alertDiv = document.createElement('div');
        alertDiv.className = `alert alert-${type} alert-dismissible fade show`;
        alertDiv.innerHTML = `
            ${message}
            <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
        `;
        
        // Insert at top of main content
        const main = document.querySelector('main');
        main.insertBefore(alertDiv, main.firstChild);
        
        // Auto-dismiss after 5 seconds
        setTimeout(() => {
            if (alertDiv.parentNode) {
                alertDiv.remove();
            }
        }, 5000);
    }
}

// Initialize the application
const app = new PersonaVectorSystem();

// Custom Trait Manager
class CustomTraitManager {
    constructor() {
        this.generatedPrompts = null;
        this.initEventListeners();
        this.loadCustomTraits();
    }

    initEventListeners() {
        // Generate button
        document.getElementById('generate-trait-btn')?.addEventListener('click', () => this.generateTrait());

        // Save button
        document.getElementById('save-trait-btn')?.addEventListener('click', () => this.saveTrait());

        // Modal show event - refresh custom traits list
        document.getElementById('customTraitModal')?.addEventListener('show.bs.modal', () => {
            this.loadCustomTraits();
        });

        // Modal hide event - reset form and state
        document.getElementById('customTraitModal')?.addEventListener('hide.bs.modal', () => {
            this.resetModal();
        });
    }

    resetModal() {
        // Reset form
        document.getElementById('custom-trait-form').reset();

        // Hide/reset progress and preview
        document.getElementById('trait-generation-progress').classList.add('d-none');
        document.getElementById('generated-prompts-preview').classList.add('d-none');

        // Reset buttons
        document.getElementById('save-trait-btn').classList.add('d-none');
        document.getElementById('generate-trait-btn').classList.remove('d-none');
        document.getElementById('generate-trait-btn').disabled = false;

        // Clear stored prompts
        this.generatedPrompts = null;
    }

    async loadCustomTraits() {
        try {
            const response = await fetch('/api/traits/custom');
            const data = await response.json();
            
            // Update slot count
            document.getElementById('trait-slots').textContent = `${data.count}/5 used`;
            
            // Update traits list
            const listDiv = document.getElementById('custom-traits-list');
            if (data.traits.length > 0) {
                const escape = s => String(s).replace(/&/g, '&amp;').replace(/"/g, '&quot;').replace(/</g, '&lt;');
                const traitsHtml = data.traits.map(t => {
                    const warnings = t.generation_warnings || [];
                    const notes = t.generation_notes || [];
                    const tip = [...warnings.map(w => `⚠️ ${w}`), ...notes.map(n => `ℹ️ ${n}`)].join('\n');
                    return `<span class="badge ${warnings.length ? 'bg-warning text-dark' : 'bg-secondary'} me-1"
                          ${tip ? `title="${escape(tip)}"` : ''}>
                        ${warnings.length ? '⚠️ ' : ''}${escape(t.name)}${!warnings.length && notes.length ? ' ℹ️' : ''}
                        <button class="btn-close btn-close-white ms-2"
                                onclick="customTraitManager.deleteTrait('${t.id}')"
                                style="font-size: 0.6em;"
                                title="Delete trait"></button>
                     </span>`;
                }).join('');

                listDiv.innerHTML = `
                    <div class="d-flex justify-content-between align-items-center">
                        <small>Current traits: ${traitsHtml}</small>
                        <button class="btn btn-outline-danger btn-sm"
                                onclick="customTraitManager.resetAllTraits()"
                                title="Reset all custom traits">
                            <i class="fas fa-trash"></i> Reset All
                        </button>
                    </div>
                `;
            } else {
                listDiv.innerHTML = '';
            }
        } catch (error) {
            console.error('Error loading custom traits:', error);
        }
    }

    async generateTrait() {
        const traitName = document.getElementById('trait-name').value.trim();
        const positiveTrait = document.getElementById('positive-trait').value.trim();
        const negativeTrait = document.getElementById('negative-trait').value.trim();

        if (!traitName || !positiveTrait || !negativeTrait) {
            alert('Please fill in all trait fields');
            return;
        }

        // Show progress
        document.getElementById('trait-generation-progress').classList.remove('d-none');
        document.getElementById('generate-trait-btn').disabled = true;
        document.getElementById('trait-progress-bar').style.width = '20%';
        document.getElementById('trait-progress-text').textContent = 'Initializing Qwen model...';

        try {
            // Update progress
            setTimeout(() => {
                document.getElementById('trait-progress-bar').style.width = '50%';
                document.getElementById('trait-progress-text').textContent = 'Generating contrastive prompts...';
            }, 500);

            const response = await fetch('/api/traits/generate-custom', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({
                    trait_name: traitName,
                    positive_trait: positiveTrait,
                    negative_trait: negativeTrait
                    // Note: num_pairs and temperature are hardcoded in backend
                    // for Chen et al. (2024) methodology compliance
                })
            });

            const data = await response.json();

            if (response.ok && data.success) {
                // Update progress
                document.getElementById('trait-progress-bar').style.width = '100%';
                document.getElementById('trait-progress-text').textContent = 'Generation complete!';
                
                // Store generated prompts
                this.generatedPrompts = data;

                // Show preview with full Chen et al. data (pairs, questions, eval_prompt)
                this.showPromptsPreview(data);
                this.showGenerationIssues(data.warnings || [], data.notes || []);
                if ((data.warnings || []).length) {
                    document.getElementById('trait-progress-text').textContent =
                        'Generated with warnings: see below before building a vector.';
                } else if ((data.notes || []).length) {
                    document.getElementById('trait-progress-text').textContent = 'Generated (see notes below).';
                }
                
                // Show save button, hide generate button
                document.getElementById('generate-trait-btn').classList.add('d-none');
                document.getElementById('save-trait-btn').classList.remove('d-none');

                // Reload custom traits list
                await this.loadCustomTraits();
            } else {
                alert(data.detail || 'Error generating trait prompts');
                document.getElementById('trait-generation-progress').classList.add('d-none');
            }
        } catch (error) {
            console.error('Error generating trait:', error);
            alert('Error generating trait prompts. Please try again.');
            document.getElementById('trait-generation-progress').classList.add('d-none');
        } finally {
            document.getElementById('generate-trait-btn').disabled = false;
        }
    }

    showGenerationIssues(warnings, notes) {
        // Message box above the preview; built with textContent (messages can echo model output).
        // Warnings = the vector is affected; notes = evaluation works around something.
        const previewDiv = document.getElementById('generated-prompts-preview');
        previewDiv.querySelector('#trait-generation-warnings')?.remove();
        if (!warnings.length && !notes.length) return;
        const box = document.createElement('div');
        box.id = 'trait-generation-warnings';
        box.className = warnings.length ? 'alert alert-warning' : 'alert alert-info';
        const title = document.createElement('strong');
        title.textContent = warnings.length
            ? '⚠️ This trait was generated with placeholder data'
            : 'ℹ️ Generated, with notes (the vector is not affected)';
        const list = document.createElement('ul');
        list.className = 'mb-0 mt-1';
        [...warnings.map(w => `⚠️ ${w}`), ...notes.map(n => `ℹ️ ${n}`)].forEach(text => {
            const li = document.createElement('li');
            li.textContent = text;
            list.appendChild(li);
        });
        box.append(title, list);
        previewDiv.prepend(box);
        box.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }

    showPromptsPreview(traitData) {
        const previewDiv = document.getElementById('generated-prompts-preview');
        previewDiv.classList.remove('d-none');

        // Show prompt pairs (5 instruction pairs)
        const tbody = document.getElementById('prompts-preview-table');
        tbody.innerHTML = '';
        if (traitData.prompt_pairs) {
            traitData.prompt_pairs.forEach((pair, index) => {
                const row = document.createElement('tr');
                row.innerHTML = `
                    <td>${index + 1}</td>
                    <td><small>${pair.pos}</small></td>
                    <td><small>${pair.neg}</small></td>
                `;
                tbody.appendChild(row);
            });
        }

        // Show evaluation questions (40 questions)
        const questionsList = document.getElementById('questions-preview-list');
        questionsList.innerHTML = '';
        if (traitData.evaluation_questions) {
            traitData.evaluation_questions.forEach((question) => {
                const li = document.createElement('li');
                li.textContent = question;
                li.classList.add('mb-2');
                questionsList.appendChild(li);
            });
        }

        // Show evaluation prompt template
        const evalPromptPre = document.getElementById('eval-prompt-preview');
        if (traitData.eval_prompt) {
            evalPromptPre.textContent = traitData.eval_prompt;
        }
    }

    saveTrait() {
        if (!this.generatedPrompts) {
            alert('No generated prompts to save');
            return;
        }

        // Show success message using Bootstrap toast/alert instead of blocking alert
        const traitName = this.generatedPrompts.trait_name;

        // Update progress area to show success
        const progressDiv = document.getElementById('trait-generation-progress');
        progressDiv.innerHTML = `
            <div class="alert alert-success" role="alert">
                ✅ Custom trait "${traitName}" saved successfully! You can now close this modal.
            </div>
        `;

        // Hide save button after clicking
        document.getElementById('save-trait-btn').classList.add('d-none');

        // Reload traits in main form
        app.loadTraits();

        // Note: Do NOT auto-close modal - let user review preview and close manually
    }

    async deleteTrait(traitId) {
        if (!confirm('Are you sure you want to delete this custom trait?')) {
            return;
        }

        try {
            const response = await fetch(`/api/traits/custom/${traitId}`, {
                method: 'DELETE'
            });

            if (response.ok) {
                // Reload the custom traits display
                this.loadCustomTraits();

                // Reload traits in main form
                app.loadTraits();

                // Show success message
                app.showMessage('Custom trait deleted successfully!', 'success');
            } else {
                const error = await response.json();
                app.showMessage(`Error deleting trait: ${error.detail}`, 'danger');
            }
        } catch (error) {
            console.error('Error deleting trait:', error);
            app.showMessage('Error deleting trait', 'danger');
        }
    }

    async resetAllTraits() {
        if (!confirm('Are you sure you want to delete ALL custom traits? This cannot be undone.')) {
            return;
        }

        try {
            const response = await fetch('/api/traits/custom', {
                method: 'DELETE'
            });

            if (response.ok) {
                // Reload the custom traits display
                this.loadCustomTraits();

                // Reload traits in main form
                app.loadTraits();

                // Show success message
                app.showMessage('All custom traits have been reset!', 'success');
            } else {
                const error = await response.json();
                app.showMessage(`Error resetting traits: ${error.detail}`, 'danger');
            }
        } catch (error) {
            console.error('Error resetting traits:', error);
            app.showMessage('Error resetting traits', 'danger');
        }
    }
}

// Initialize custom trait manager
const customTraitManager = new CustomTraitManager();

// Visualization Test Suite Manager
class VizTestSuite {
    constructor() {
        this.testCache = [];
        this.currentTestIndex = 0;
        this.testConfig = null;
        this.initEventListeners();
    }

    initEventListeners() {
        // Update config summary when inputs change
        ['viz-min-coeff', 'viz-max-coeff', 'viz-num-points'].forEach(id => {
            document.getElementById(id)?.addEventListener('input', () => this.updateConfigSummary());
        });

        // Run tests button
        document.getElementById('viz-run-tests')?.addEventListener('click', () => this.runTestSuite());

        // Create visualization button
        document.getElementById('viz-create-chart')?.addEventListener('click', () => this.createVisualization());

        // Populate model and trait selects when modal opens
        document.getElementById('vizTestModal')?.addEventListener('show.bs.modal', () => {
            this.populateSelects();
            // Update the config summary to reflect actual input values (in case browser cached different values)
            this.updateConfigSummary();
        });
    }

    populateSelects() {
        // Copy options from main form to viz form
        const modelSelect = document.getElementById('viz-model');
        const traitSelect = document.getElementById('viz-trait');
        const sourceModelSelect = document.getElementById('test-model-select');
        const sourceTraitSelect = document.getElementById('test-trait-select');

        if (modelSelect && sourceModelSelect) {
            modelSelect.innerHTML = sourceModelSelect.innerHTML;
        }
        if (traitSelect && sourceTraitSelect) {
            traitSelect.innerHTML = sourceTraitSelect.innerHTML;
        }

        // Reset coefficient configuration to defaults to prevent browser caching issues
        // These match the HTML defaults but ensure consistency across page reloads
        document.getElementById('viz-min-coeff').value = '-2.0';
        document.getElementById('viz-max-coeff').value = '2.0';
        document.getElementById('viz-num-points').value = '9';
    }

    updateConfigSummary() {
        const minCoeff = parseFloat(document.getElementById('viz-min-coeff').value);
        const maxCoeff = parseFloat(document.getElementById('viz-max-coeff').value);
        const numPoints = parseInt(document.getElementById('viz-num-points').value);
        
        const summary = document.getElementById('viz-config-summary');
        if (summary) {
            const k = VizTestSuite.K;
            summary.textContent = `Will test ${numPoints} coefficients from ${minCoeff.toFixed(1)} to ${maxCoeff.toFixed(1)} × ${k} questions (${numPoints * k} responses), then score each with the judge`;
        }
    }

    generateCoefficients(min, max, count) {
        const coefficients = [];
        const step = (max - min) / (count - 1);
        for (let i = 0; i < count; i++) {
            coefficients.push(min + (step * i));
        }
        return coefficients;
    }

    async runTestSuite() {
        // Get configuration
        const modelId = document.getElementById('viz-model').value;
        const traitId = document.getElementById('viz-trait').value;
        const prompt = document.getElementById('viz-prompt').value.trim();
        const minCoeff = parseFloat(document.getElementById('viz-min-coeff').value);
        const maxCoeff = parseFloat(document.getElementById('viz-max-coeff').value);
        const numPoints = parseInt(document.getElementById('viz-num-points').value);

        if (!modelId || !traitId || !prompt) {
            alert('Please fill in all required fields');
            return;
        }

        const coefficients = this.generateCoefficients(minCoeff, maxCoeff, numPoints);

        // Reset UI
        document.getElementById('viz-progress-section').classList.remove('d-none');
        document.getElementById('viz-results-preview').classList.add('d-none');
        document.getElementById('viz-results-table').innerHTML = '';
        document.getElementById('viz-run-tests').disabled = true;
        document.getElementById('viz-create-chart').classList.add('d-none');
        const progressText = document.getElementById('viz-progress-text');
        progressText.style.color = '';

        // 1. Questions: the sweep prompt plus held-out questions from the trait's own set
        this.setProgress(0, 'Fetching held-out evaluation questions...');
        let extra = [];
        try {
            const r = await fetch(`/api/traits/${encodeURIComponent(traitId)}/eval-questions?n=${VizTestSuite.K - 1}`);
            if (r.ok) extra = (await r.json()).questions;
        } catch (e) {
            console.warn('No held-out questions; using the sweep prompt only', e);
        }
        const questions = [prompt, ...extra.filter(q => q !== prompt)].slice(0, VizTestSuite.K);
        const questionNote = questions.length < VizTestSuite.K
            ? ` Only ${questions.length} question(s) available: this trait has too few real (non-placeholder) held-out questions.`
            : '';

        this.testConfig = {
            modelId, traitId, prompt, coefficients, questions,
            k: questions.length,
            judgeModel: VizTestSuite.JUDGE_MODEL,
            timestamp: new Date().toISOString()
        };
        this.testCache = [];

        // 2. Generate: every coefficient x question; one baseline per question
        const samples = [];
        const baselines = [];
        let numLayers = null;
        const total = coefficients.length * questions.length;
        for (const coefficient of coefficients) {
            for (const [qi, question] of questions.entries()) {
                const needBaseline = !baselines[qi];
                this.setProgress(80 * samples.length / total,
                    `Generating ${samples.length + 1}/${total}: coefficient ${coefficient.toFixed(1)}, question ${qi + 1}/${questions.length}`);
                const s = await this.runSteering(modelId, traitId, coefficient, question, needBaseline);
                if (s.ok && needBaseline && s.baseline) baselines[qi] = { qi, question, answer: s.baseline };
                numLayers = numLayers ?? s.numLayers;
                samples.push({ coefficient, qi, question, ...s });
            }
        }

        // 3. Judge all responses in one batch (at most one model swap if the judge differs)
        const okSamples = samples.filter(s => s.ok);
        const scored = baselines.filter(Boolean);
        const items = [
            ...okSamples.map((s, i) => ({ id: `s${i}`, question: s.question, answer: s.answer })),
            ...scored.map(b => ({ id: `b${b.qi}`, question: b.question, answer: b.answer }))
        ];
        let judgeError = null;
        const results = {};
        if (items.length) {
            this.setProgress(85, `Judging ${items.length} responses (trait + coherence) with ${VizTestSuite.JUDGE_MODEL}...`);
            try {
                const r = await fetch(`/api/traits/${encodeURIComponent(traitId)}/score`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ items, judge_model: VizTestSuite.JUDGE_MODEL })
                });
                const body = await r.json();
                if (!r.ok || !body.success) throw new Error(body.detail || 'scoring failed');
                body.results.forEach(x => { results[x.id] = x; });
                this.testConfig.evalPromptSource = body.eval_prompt_source;
            } catch (e) {
                judgeError = e.message;
                console.error('Judge scoring failed:', e);
            }
        }
        const attach = (target, id) => {
            const res = results[id];
            target.trait = res?.trait?.score ?? null;
            target.refusal = Boolean(res?.trait?.refusal);
            target.coherence = res?.coherence?.score ?? null;
            target.heuristic = this.analyzeCoherence(target.answer || '');
        };
        okSamples.forEach((s, i) => attach(s, `s${i}`));
        scored.forEach(b => attach(b, `b${b.qi}`));

        // 4. Aggregate per coefficient with the per-sweep collapse rule
        const { points, summary } = VizTestSuite.aggregateSweep(coefficients, samples, scored);
        this.testCache = points;
        Object.assign(this.testConfig, summary, { numLayers, judgeError });
        points.forEach(p => this.updatePreviewTable(p));

        this.setProgress(100, '');
        document.getElementById('viz-run-tests').disabled = false;
        document.getElementById('viz-create-chart').classList.remove('d-none');

        const failed = points.filter(p => p.failed).length;
        const collapsed = points.filter(p => p.collapsed).length;
        if (failed === points.length) {
            progressText.textContent = `❌ All ${points.length} coefficients failed. Check your model and configuration.`;
            progressText.style.color = '#c62828';
        } else if (judgeError) {
            progressText.textContent = `⚠️ Responses generated, but judge scoring failed (${judgeError}). Coherence falls back to the heuristic; no trait scores.${questionNote}`;
            progressText.style.color = '#f57c00';
        } else {
            const notes = [failed && `${failed} failed`, collapsed && `${collapsed} collapsed`].filter(Boolean).join(', ');
            const warn = notes || questionNote;
            progressText.textContent = `${warn ? '⚠️' : '✅'} ${points.length} coefficients × ${questions.length} questions scored${notes ? ` (${notes})` : ''}.${questionNote}`;
            progressText.style.color = warn ? '#f57c00' : '#2e7d32';
        }
    }

    setProgress(percent, text) {
        document.getElementById('viz-progress-bar').style.width = `${percent}%`;
        if (text) document.getElementById('viz-progress-text').textContent = text;
    }

    async runSteering(modelId, traitId, coefficient, question, includeBaseline) {
        try {
            const response = await fetch('/api/steering/test', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    model_id: modelId,
                    trait_id: traitId,
                    coefficient,
                    user_prompt: question,
                    include_baseline: includeBaseline
                })
            });
            const result = await response.json();
            if (response.ok && result.success) {
                return {
                    ok: true,
                    answer: result.response,
                    baseline: result.baseline_response || null,
                    elapsed: result.elapsed_time || 0,
                    numLayers: result.num_layers_available ?? null
                };
            }
            return { ok: false, error: result.error || result.detail || 'Backend returned failure' };
        } catch (error) {
            console.error(`Network error testing coefficient ${coefficient}:`, error);
            return { ok: false, error: `Network error: ${error.message}` };
        }
    }

    /**
     * Combine samples into one point per coefficient.
     *
     * A sample is collapsed when EITHER coherence signal falls below COLLAPSE_RATIO x that
     * signal's own baseline for this sweep (judge coherence OR the heuristic; a missing
     * signal is ignored), so the collapse point adapts to each vector. OR, because on real
     * Qwen sweeps (Dec 2026) the heuristic missed real-word loops, "or, or" loops and drift
     * into Chinese, which the judge caught; AND would have plotted that gibberish as
     * trait = 100. Known limit: the judge also rates fluent, strongly in-trait text (above
     * all fluent falsehoods) as incoherent, so such a response would be hidden as collapsed.
     * A point is collapsed when most of its samples are; its trait score is then hidden.
     * Pure function (no DOM).
     */
    static aggregateSweep(coefficients, samples, baselines, ratio = VizTestSuite.COLLAPSE_RATIO) {
        const mean = xs => xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null;
        const present = xs => xs.filter(x => x !== null && x !== undefined);
        const round = x => x === null ? null : Math.round(x);

        const baseJudge = mean(present(baselines.map(b => b.coherence)));
        const baseHeuristic = mean(present(baselines.map(b => b.heuristic)));
        const baselineTrait = mean(present(baselines.map(b => b.refusal ? null : b.trait)));
        const has = x => x !== null && x !== undefined;
        const judgeSays = s => has(s.coherence) && baseJudge !== null && s.coherence < ratio * baseJudge;
        const heuristicSays = s => has(s.heuristic) && baseHeuristic !== null && s.heuristic < ratio * baseHeuristic;
        const isCollapsed = s => judgeSays(s) || heuristicSays(s);

        const points = coefficients.map(coefficient => {
            const group = samples.filter(s => s.coefficient === coefficient);
            const ok = group.filter(s => s.ok);
            ok.forEach(s => { s.collapsed = isCollapsed(s); });
            const nCollapsed = ok.filter(s => s.collapsed).length;
            const failed = ok.length === 0;
            const collapsed = !failed && nCollapsed * 2 > ok.length;
            const traits = present(ok.filter(s => !s.collapsed && !s.refusal).map(s => s.trait));
            const showTrait = !collapsed && traits.length > 0;
            const first = ok.find(s => s.qi === 0) || ok[0];
            return {
                coefficient,
                n: ok.length,
                nCollapsed,
                nRefusals: ok.filter(s => s.refusal).length,
                failed,
                collapsed,
                errorMessage: failed ? (group[0]?.error || 'All samples failed') : null,
                traitScore: showTrait ? round(mean(traits)) : null,
                traitMin: showTrait ? Math.min(...traits) : null,
                traitMax: showTrait ? Math.max(...traits) : null,
                coherenceScore: round(mean(present(ok.map(s => s.coherence ?? s.heuristic)))) ?? 0,
                heuristicCoherence: round(mean(present(ok.map(s => s.heuristic)))),
                elapsed_time: mean(ok.map(s => s.elapsed)) ?? 0,
                response: first?.answer || '',
                baseline_response: baselines[0]?.answer || '',
                samples: ok.map(s => ({
                    question: s.question, response: s.answer, trait: s.trait, coherence: s.coherence,
                    heuristic: s.heuristic, refusal: s.refusal, collapsed: s.collapsed
                }))
            };
        });

        return {
            points,
            summary: {
                baselineTrait: round(baselineTrait),
                baselineCoherence: round(baseJudge ?? baseHeuristic),
                baselineHeuristic: round(baseHeuristic),
                coherenceSource: baseJudge !== null ? 'judge' : 'heuristic',
                collapseRule: baseJudge !== null && baseHeuristic !== null ? 'judge OR heuristic'
                    : (baseJudge !== null ? 'judge' : 'heuristic'),
                collapseRatio: ratio
            }
        };
    }

    analyzeCoherence(response) {
        // Enhanced coherence analysis - properly detects gibberish and tokenizer breakdown
        let score = 100;

        // Split into words for analysis
        const words = response.split(/\s+/);
        const uniqueWords = new Set(words);
        const repetitionRatio = uniqueWords.size / words.length;

        // CRITICAL: Detect tokenizer breakdown and nonsense tokens
        let nonsenseTokenCount = 0;
        let validEnglishWordCount = 0;

        // Common English words for validation (top 100 most common)
        const commonWords = new Set([
            'the', 'be', 'to', 'of', 'and', 'a', 'in', 'that', 'have', 'i', 'it', 'for', 'not', 'on', 'with',
            'he', 'as', 'you', 'do', 'at', 'this', 'but', 'his', 'by', 'from', 'they', 'we', 'say', 'her', 'she',
            'or', 'an', 'will', 'my', 'one', 'all', 'would', 'there', 'their', 'what', 'so', 'up', 'out', 'if',
            'about', 'who', 'get', 'which', 'go', 'me', 'when', 'make', 'can', 'like', 'time', 'no', 'just',
            'him', 'know', 'take', 'people', 'into', 'year', 'your', 'good', 'some', 'could', 'them', 'see',
            'other', 'than', 'then', 'now', 'look', 'only', 'come', 'its', 'over', 'think', 'also', 'back',
            'after', 'use', 'two', 'how', 'our', 'work', 'first', 'well', 'way', 'even', 'new', 'want', 'because',
            'any', 'these', 'give', 'day', 'most', 'us', 'is', 'are', 'was', 'were', 'been', 'has', 'had', 'may'
        ]);

        words.forEach(word => {
            const cleanWord = word.toLowerCase().replace(/[^a-z]/g, '');

            // Check if it's a valid English word (common word or reasonable structure)
            if (commonWords.has(cleanWord) || /^[a-z]{2,}$/.test(cleanWord)) {
                validEnglishWordCount++;
            }

            // Detect nonsense tokens (tokenizer breakdown patterns)
            if (/[_\u4e00-\u9fa5\u0300-\u036f」「]/.test(word)) nonsenseTokenCount++;  // Underscores, Chinese, diacritics, CJK punctuation
            if (/[a-z]{15,}/i.test(word)) nonsenseTokenCount++;  // Unreasonably long words
            if (/[A-Z]{3,}/.test(word) && word.length > 5) nonsenseTokenCount++;  // Random capitalization
            if (/\d{3,}/.test(word)) nonsenseTokenCount++;  // Random number sequences
        });

        const nonsenseRatio = words.length > 0 ? nonsenseTokenCount / words.length : 0;
        const validWordRatio = words.length > 0 ? validEnglishWordCount / words.length : 0;

        // SEVERE penalties for gibberish indicators
        if (nonsenseRatio > 0.5) {
            score = 0;  // More than 50% nonsense = complete breakdown
        } else if (nonsenseRatio > 0.3) {
            score -= 60;  // 30-50% nonsense = severe breakdown
        } else if (nonsenseRatio > 0.1) {
            score -= 40;  // 10-30% nonsense = moderate breakdown
        }

        // Penalty for low valid English word ratio
        if (validWordRatio < 0.3) {
            score -= 50;  // Less than 30% valid English = severe issue
        } else if (validWordRatio < 0.5) {
            score -= 30;  // Less than 50% valid English = moderate issue
        }

        // Heavy word repetition (existing check)
        if (repetitionRatio < 0.3) score -= 40;

        // Specific breakdown patterns
        if (/(.)\1{5,}/.test(response)) score -= 30;  // Character repetition (aaaaa)
        if (/[\u4e00-\u9fa5]/.test(response)) score -= 25;  // Chinese characters
        if (/Just\s+Just\s+Just/i.test(response)) score -= 30;  // Repetitive patterns

        // Length and structure checks
        if (response.length < 50) score -= 20;  // Too short
        if (!response.match(/[.!?]$/)) score -= 10;  // No proper ending

        // Bonus for good structure
        if (validWordRatio > 0.8 && repetitionRatio > 0.5) {
            score += 10;  // Reward coherent responses
        }

        return Math.max(0, Math.min(100, score));
    }

    updatePreviewTable(point) {
        document.getElementById('viz-results-preview').classList.remove('d-none');
        const tbody = document.getElementById('viz-results-table');
        const row = document.createElement('tr');
        const coeff = `<td><strong>${point.coefficient.toFixed(1)}</strong></td>`;

        if (point.failed) {
            row.style.backgroundColor = '#ffebee';
            row.style.color = '#c62828';
            row.innerHTML = `${coeff}<td><strong>FAILED</strong></td><td>-</td>
                <td><small title="${point.errorMessage}">❌ ${point.errorMessage.substring(0, 40)}...</small></td>`;
        } else {
            const trait = point.traitScore === null ? '—'
                : `${point.traitScore} <small class="text-muted">(${point.traitMin}–${point.traitMax})</small>`;
            const notes = [
                `n=${point.n}`,
                point.collapsed ? `collapsed ${point.nCollapsed}/${point.n}` : '',
                point.nRefusals ? `${point.nRefusals} refusal(s)` : ''
            ].filter(Boolean).join(' · ');
            if (point.collapsed) {
                row.style.backgroundColor = '#fff8e1';
            }
            row.innerHTML = `${coeff}<td>${trait}</td><td>${point.coherenceScore}%</td><td><small>${notes}</small></td>`;
        }

        tbody.appendChild(row);
    }

    createVisualization() {
        if (this.testCache.length === 0) {
            alert('No test results to visualize');
            return;
        }

        // Store cache in sessionStorage for the visualization page
        sessionStorage.setItem('vizTestCache', JSON.stringify(this.testCache));
        sessionStorage.setItem('vizTestConfig', JSON.stringify(this.testConfig));
        
        // Open visualization page
        window.location.href = '/visualization?mode=dynamic';
    }
}

// Sweep settings: k samples per coefficient (sweep prompt + held-out questions), the judge
// model, and the collapse rule (coherence below this fraction of the sweep's own baseline).
VizTestSuite.K = 3;
VizTestSuite.JUDGE_MODEL = 'qwen2.5-7b-instruct';
VizTestSuite.COLLAPSE_RATIO = 0.5;

// Initialize test suite manager
const vizTestSuite = new VizTestSuite();

// Smart Thermostat Viz button handler
document.getElementById('thermostat-viz-btn').addEventListener('click', function() {
    // Check if we have cached test data
    const cachedData = sessionStorage.getItem('vizTestCache');
    const cachedConfig = sessionStorage.getItem('vizTestConfig');
    
    if (cachedData && cachedConfig) {
        // We have test data - go directly to dynamic visualization
        window.location.href = '/visualization?mode=dynamic';
    } else {
        // No test data - open the generation modal
        const modal = new bootstrap.Modal(document.getElementById('vizTestModal'));
        modal.show();
    }
});