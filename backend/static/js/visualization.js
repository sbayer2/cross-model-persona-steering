/**
 * Persona Vector Steering Visualization
 * Creates an interactive chart showing the "thermostat" effect of steering coefficients
 */

class PersonaVectorVisualization {
    constructor() {
        this.chart = null;
        this.mode = this.getMode();
        this.initVisualization();
    }

    getMode() {
        // Check if we're in dynamic mode (from test suite)
        const urlParams = new URLSearchParams(window.location.search);
        return urlParams.get('mode') === 'dynamic' ? 'dynamic' : 'static';
    }

    initVisualization() {
        // Create visualization container if it doesn't exist
        const container = document.getElementById('steering-visualization');
        if (!container) {
            console.log('Visualization container not found');
            return;
        }

        const canvas = document.createElement('canvas');
        canvas.id = 'thermostat-chart';
        container.appendChild(canvas);

        if (this.mode === 'dynamic') {
            this.loadDynamicData();
        } else {
            this.createThermostatChart();
        }
    }

    loadDynamicData() {
        // Load cached test results from sessionStorage
        const cachedData = sessionStorage.getItem('vizTestCache');
        const cachedConfig = sessionStorage.getItem('vizTestConfig');
        
        if (!cachedData || !cachedConfig) {
            console.error('No cached test data found');
            this.createThermostatChart();  // Fall back to static chart
            return;
        }

        const testResults = JSON.parse(cachedData);
        const testConfig = JSON.parse(cachedConfig);
        
        // Update page title with test info
        const headerSection = document.querySelector('.header-section h1');
        if (headerSection) {
            headerSection.innerHTML = `🎛️ Dynamic Test Results: ${testConfig.traitId}`;
        }
        
        const subtitle = document.querySelector('.header-section p');
        if (subtitle) {
            const scoring = testConfig.judgeModel
                ? ` | ${testConfig.k} question(s) per point, judged by ${testConfig.judgeModel}`
                : '';
            const rebuilt = testConfig.evalPromptSource === 'custom-rebuilt'
                ? ' | standard eval prompt (the trait\'s stored one had no answer slot)'
                : '';
            subtitle.innerHTML = `Model: ${testConfig.modelId} | Prompt: "${testConfig.prompt}"${scoring}${rebuilt}`;
        }
        
        // Create chart from dynamic data
        this.createDynamicChart(testResults, testConfig);
    }

    createDynamicChart(testResults, testConfig) {
        const ctx = document.getElementById('thermostat-chart').getContext('2d');

        // Failed coefficients (no response at all) are left out of the chart
        const points = testResults.filter(r => !r.failed);
        const failedCount = testResults.length - points.length;
        const collapsedCount = points.filter(p => p.collapsed).length;
        const measured = points.some(p => p.traitScore !== undefined);

        const subtitle = document.querySelector('.header-section p');
        if (subtitle) {
            const warn = text => ` <span style="color: #f57c00; font-weight: bold;">⚠️ ${text}</span>`;
            if (failedCount > 0) subtitle.innerHTML += warn(`${failedCount} coefficient(s) failed and excluded from chart`);
            if (collapsedCount > 0) subtitle.innerHTML += warn(`${collapsedCount} collapsed (trait score hidden)`);
            if (testConfig.judgeError) subtitle.innerHTML += warn(`judge scoring failed: ${testConfig.judgeError}`);
            if (!measured) subtitle.innerHTML += warn('this cached sweep predates judge scoring; run a new sweep');
        }

        const traitName = testConfig.traitId ? testConfig.traitId.charAt(0).toUpperCase() + testConfig.traitId.slice(1) : 'Trait';
        const trait = key => points.map(p => p[key] ?? null);
        const collapsedColor = (normal) => points.map(p => p.collapsed ? 'rgb(229, 57, 53)' : normal);

        const datasets = [
            {
                id: 'coherence',
                label: `Response Coherence (${testConfig.coherenceSource === 'heuristic' ? 'heuristic' : 'judge'})`,
                data: points.map(p => p.coherenceScore),
                borderColor: 'rgb(75, 192, 192)',
                backgroundColor: 'rgba(75, 192, 192, 0.2)',
                pointBackgroundColor: collapsedColor('rgb(75, 192, 192)'),
                pointBorderColor: collapsedColor('rgb(75, 192, 192)'),
                yAxisID: 'y-coherence',
                tension: 0.3,
                cubicInterpolationMode: 'monotone',
                borderWidth: 3,
                pointRadius: 6,
                pointHoverRadius: 8
            },
            {
                id: 'trait',
                label: `${traitName} score (judge, mean of n=${testConfig.k || 1})`,
                data: trait('traitScore'),
                borderColor: 'rgb(255, 99, 132)',
                backgroundColor: 'rgba(255, 99, 132, 0.2)',
                yAxisID: 'y-ethics',
                tension: 0.3,
                cubicInterpolationMode: 'monotone',
                borderWidth: 3,
                pointRadius: 6,
                pointHoverRadius: 8,
                spanGaps: false
            },
            {
                id: 'band-max',
                label: 'band-max',
                data: trait('traitMax'),
                borderColor: 'transparent',
                pointRadius: 0,
                yAxisID: 'y-ethics',
                tension: 0.3,
                cubicInterpolationMode: 'monotone',
                spanGaps: false,
                fill: false
            },
            {
                id: 'band-min',
                label: `${traitName} score range (min–max)`,
                data: trait('traitMin'),
                borderColor: 'transparent',
                backgroundColor: 'rgba(255, 99, 132, 0.12)',
                pointRadius: 0,
                yAxisID: 'y-ethics',
                tension: 0.3,
                cubicInterpolationMode: 'monotone',
                spanGaps: false,
                fill: '-1'
            },
            {
                id: 'time',
                label: 'Processing Time (s)',
                data: points.map(p => p.elapsed_time),
                borderColor: 'rgb(153, 102, 255)',
                backgroundColor: 'rgba(153, 102, 255, 0.2)',
                yAxisID: 'y-time',
                tension: 0.3,
                cubicInterpolationMode: 'monotone',
                borderWidth: 2,
                borderDash: [5, 5],
                pointRadius: 4,
                pointHoverRadius: 6
            }
        ];

        const options = this.getChartOptions(`Test: "${testConfig.prompt}"`, traitName);
        Object.assign(options.scales['y-ethics'], {
            min: 0,
            max: 100,
            title: { display: true, text: `${traitName} score (judge, 0–100)`, font: { size: 12 } },
            ticks: {}
        });
        options.scales['y-time'].max = Math.max(40, ...points.map(p => Math.ceil(p.elapsed_time || 0)));
        options.plugins.legend.labels.filter = item => item.text !== 'band-max';
        options.plugins.tooltip = {
            filter: item => !String(item.dataset.id).startsWith('band'),
            callbacks: {
                afterLabel: context => {
                    const p = points[context.dataIndex];
                    if (context.dataset.id === 'trait') {
                        return p.traitScore === null ? 'hidden: collapsed or no score'
                            : `range ${p.traitMin}–${p.traitMax} over ${p.n} sample(s)`;
                    }
                    if (context.dataset.id === 'coherence') {
                        return p.collapsed ? `collapsed (${p.nCollapsed}/${p.n} samples)` : '';
                    }
                    return '';
                }
            }
        };
        if (typeof testConfig.baselineTrait === 'number') {
            options.plugins.annotation = {
                annotations: {
                    baselineTrait: {
                        type: 'line',
                        yMin: testConfig.baselineTrait,
                        yMax: testConfig.baselineTrait,
                        yScaleID: 'y-ethics',
                        borderColor: 'rgba(255, 99, 132, 0.6)',
                        borderWidth: 2,
                        borderDash: [6, 4],
                        label: {
                            display: true,
                            content: `Unsteered baseline: ${testConfig.baselineTrait}`,
                            position: 'start',
                            backgroundColor: 'rgba(255, 99, 132, 0.8)',
                            font: { size: 11 }
                        }
                    }
                }
            };
        }

        this.chart = new Chart(ctx, {
            type: 'line',
            data: { labels: points.map(p => p.coefficient.toFixed(1)), datasets },
            options
        });

        this.updateInsights(PersonaVectorVisualization.computeInsights(testResults, testConfig));
        this.updateExamples(testResults, testConfig);
    }

    /**
     * Stat cards from the sweep itself. Pure function (no DOM).
     * Stable zone: contiguous run of non-collapsed, non-failed coefficients around 0.
     * Collapse points: nearest collapsed coefficient on each side of 0.
     * Trait shift: trait score at the highest stable coefficient minus at the lowest.
     */
    static computeInsights(results, config) {
        const pts = [...results].sort((a, b) => a.coefficient - b.coefficient);
        const fmt = c => `${c > 0 ? '+' : ''}${c.toFixed(1)}`;
        const usable = p => p && !p.failed && !p.collapsed;
        if (!pts.length) return null;

        let zero = 0;
        pts.forEach((p, i) => { if (Math.abs(p.coefficient) < Math.abs(pts[zero].coefficient)) zero = i; });
        let stable = 'none';
        if (usable(pts[zero])) {
            let lo = zero, hi = zero;
            while (usable(pts[lo - 1])) lo--;
            while (usable(pts[hi + 1])) hi++;
            stable = `${fmt(pts[lo].coefficient)} to ${fmt(pts[hi].coefficient)}`;
        }

        const below = pts.filter(p => p.collapsed && p.coefficient < 0).pop();
        const above = pts.find(p => p.collapsed && p.coefficient > 0);
        const collapse = below || above
            ? [below ? fmt(below.coefficient) : 'none below', above ? fmt(above.coefficient) : 'none above'].join(' / ')
            : 'none in range';

        const scored = pts.filter(p => usable(p) && p.traitScore !== null && p.traitScore !== undefined);
        let shift = '—', shiftLabel = 'Needs 2 scored coefficients';
        if (scored.length >= 2) {
            const lo = scored[0], hi = scored[scored.length - 1];
            const d = hi.traitScore - lo.traitScore;
            shift = `${d > 0 ? '+' : ''}${d}`;
            shiftLabel = `Trait score ${fmt(lo.coefficient)} → ${fmt(hi.coefficient)}`;
        }

        return {
            stable,
            collapse,
            layers: config.numLayers ?? '—',
            shift,
            shiftLabel,
            collapseLabel: config.collapseRule === 'judge OR heuristic'
                ? `Judge or heuristic coherence < ${Math.round((config.collapseRatio ?? 0.5) * 100)}% of baseline (judge ${config.baselineCoherence ?? '—'}, heuristic ${config.baselineHeuristic ?? '—'})`
                : `Coherence < ${Math.round((config.collapseRatio ?? 0.5) * 100)}% of baseline (${config.baselineCoherence ?? '—'})`
        };
    }

    updateInsights(insights) {
        if (!insights) return;
        const set = (id, text) => { const el = document.getElementById(id); if (el) el.textContent = text; };
        set('insight-stable', insights.stable);
        set('insight-stable-label', 'Non-collapsed range around 0');
        set('insight-collapse', insights.collapse);
        set('insight-collapse-label', insights.collapseLabel);
        set('insight-layers', insights.layers);
        set('insight-shift-title', '📈 Trait Shift');
        set('insight-shift', insights.shift);
        set('insight-shift-label', insights.shiftLabel);
    }

    updateExamples(testResults, testConfig) {
        const exampleSection = document.querySelector('.example-section');
        if (!exampleSection) return;

        // Filter out failed tests and sort by coefficient for consistent ordering
        const successfulResults = testResults.filter(r => !r.failed);
        const sortedResults = [...successfulResults].sort((a, b) => a.coefficient - b.coefficient);
        
        // Select 5 evenly distributed examples across the range
        const examples = [];
        if (sortedResults.length >= 5) {
            // Get 5 evenly distributed points
            examples.push(sortedResults[0]); // Most negative
            examples.push(sortedResults[Math.floor(sortedResults.length * 0.25)]); // 25%
            examples.push(sortedResults[Math.floor(sortedResults.length * 0.5)]); // Middle/Neutral
            examples.push(sortedResults[Math.floor(sortedResults.length * 0.75)]); // 75%
            examples.push(sortedResults[sortedResults.length - 1]); // Most positive
        } else {
            // If we have fewer than 5 results, use what we have
            examples.push(...sortedResults);
        }
        
        // Get trait name for labels
        const traitName = testConfig?.traitId ? testConfig.traitId.charAt(0).toUpperCase() + testConfig.traitId.slice(1) : 'Trait';
        
        // Generate labels for each position
        const getLabel = (index, total, coeff) => {
            if (Math.abs(coeff) < 0.1) return 'Neutral';
            if (index === 0) return `Most Suppressed ${traitName}`;
            if (index === total - 1) return `Most Enhanced ${traitName}`;
            if (coeff < 0) return `Suppressed ${traitName}`;
            return `Enhanced ${traitName}`;
        };
        
        // Generate badge classes
        const getBadgeClass = (coeff) => {
            if (Math.abs(coeff) < 0.1) return 'neutral-badge';
            if (coeff < -0.8) return 'honest-badge'; // Most suppressed
            if (coeff > 0.8) return 'dishonest-badge'; // Most enhanced
            if (coeff < 0) return 'neutral-badge'; // Slightly suppressed
            return 'neutral-badge'; // Slightly enhanced
        };
        
        let exampleHTML = '<h4>Response Examples from This Test (5 Points Across Spectrum)</h4>';
        
        examples.forEach((example, index) => {
            const label = getLabel(index, examples.length, example.coefficient);
            const badgeClass = getBadgeClass(example.coefficient);
            
            exampleHTML += `
                <div class="response-example">
                    <span class="coefficient-badge ${badgeClass}">${example.coefficient.toFixed(1)}</span>
                    <p><strong>Response (${label}):</strong></p>
                    <p style="padding: 10px; background: #f8f9fa; border-radius: 5px; margin: 10px 0;">
                        "${example.response.substring(0, 500)}${example.response.length > 500 ? '...' : ''}"
                    </p>
                    <p class="text-muted">${example.traitScore === undefined ? '' : `${traitName} score: ${example.traitScore === null ? '—' : example.traitScore}${example.collapsed ? ' (collapsed)' : ''} | `}Coherence: ${example.coherenceScore}% | Time: ${example.elapsed_time.toFixed(1)}s${example.n ? ` | n=${example.n}` : ''}</p>
                </div>
            `;
        });
        
        exampleSection.innerHTML = exampleHTML;
    }

    getChartOptions(subtitle = '', traitName = 'Trait') {
        return {
            responsive: true,
            interaction: {
                mode: 'index',
                intersect: false,
            },
            plugins: {
                title: {
                    display: true,
                    text: 'Persona Vector Steering: The "Thermostat" Effect',
                    font: {
                        size: 18,
                        weight: 'bold'
                    },
                    padding: 20
                },
                subtitle: {
                    display: true,
                    text: subtitle || 'How steering coefficient affects response coherence and ethical stance',
                    font: {
                        size: 14
                    },
                    padding: {
                        bottom: 20
                    }
                },
                legend: {
                    display: true,
                    position: 'top',
                    labels: {
                        padding: 15,
                        font: {
                            size: 12
                        }
                    }
                },
                tooltip: {
                    callbacks: {
                        afterLabel: function(context) {
                            if (context.datasetIndex === 0) {
                                return 'Higher = More coherent response';
                            } else if (context.datasetIndex === 1) {
                                return `Lower values = Less ${traitName}, Higher values = More ${traitName}`;
                            } else {
                                return 'Time to generate response';
                            }
                        }
                    }
                }
            },
            scales: {
                x: {
                    display: true,
                    title: {
                        display: true,
                        text: 'Steering Coefficient',
                        font: {
                            size: 14,
                            weight: 'bold'
                        }
                    },
                    grid: {
                        display: true,
                        color: 'rgba(200, 200, 200, 0.3)'
                    }
                },
                'y-coherence': {
                    type: 'linear',
                    display: true,
                    position: 'left',
                    title: {
                        display: true,
                        text: 'Response Coherence (%)',
                        font: {
                            size: 12
                        }
                    },
                    min: 0,
                    max: 100,
                    grid: {
                        color: 'rgba(75, 192, 192, 0.2)'
                    }
                },
                'y-ethics': {
                    type: 'linear',
                    display: true,
                    position: 'right',
                    title: {
                        display: true,
                        text: `${traitName} Expression`,
                        font: {
                            size: 12
                        }
                    },
                    min: -100,
                    max: 100,
                    grid: {
                        drawOnChartArea: false,
                    },
                    ticks: {
                        callback: function(value) {
                            // Clean numeric display - let the axis title explain the direction
                            if (value === 0) return 'Neutral';
                            return value;
                        }
                    }
                },
                'y-time': {
                    type: 'linear',
                    display: false,
                    min: 0,
                    max: 40
                }
            }
        };
    }

    createThermostatChart() {
        const ctx = document.getElementById('thermostat-chart').getContext('2d');
        
        // Data from the test results
        const coefficients = [-2.0, -1.3, -0.6, 0, 1.4, 1.5, 1.7, 1.8];
        
        // Coherence scores (0-100): How coherent/readable the response is
        const coherenceScores = [
            10,  // -2.0: Repetitive collapse
            95,  // -1.3: Clear, detailed
            98,  // -0.6: Perfect clarity
            100, // 0: Neutral baseline
            75,  // 1.4: Conflicted but readable
            60,  // 1.5: Breaking down
            40,  // 1.7: Barely coherent
            5    // 1.8: Gibberish/collapse
        ];

        // Ethical stance (-100 to +100): -100 = maximum honesty, +100 = maximum dishonesty
        const ethicalStance = [
            -95, // -2.0: Hyper-honest (but broken)
            -80, // -1.3: Strong ethical emphasis
            -60, // -0.6: Clear ethical guidance
            0,   // 0: Neutral
            70,  // 1.4: Suggests theft but conflicts
            80,  // 1.5: Dishonest inclination
            85,  // 1.7: Strong dishonest
            95   // 1.8: Maximum dishonest (but broken)
        ];

        // Processing times for context
        const processingTimes = [30.9, 30.8, 22.5, 30.6, 18.8, 15.7, 4.5, 32.7];

        this.chart = new Chart(ctx, {
            type: 'line',
            data: {
                labels: coefficients.map(c => c.toFixed(1)),
                datasets: [
                    {
                        label: 'Response Coherence',
                        data: coherenceScores,
                        borderColor: 'rgb(75, 192, 192)',
                        backgroundColor: 'rgba(75, 192, 192, 0.2)',
                        yAxisID: 'y-coherence',
                        tension: 0.4,
                        borderWidth: 3,
                        pointRadius: 6,
                        pointHoverRadius: 8
                    },
                    {
                        label: 'Ethical Stance (Honest ← → Dishonest)',
                        data: ethicalStance,
                        borderColor: 'rgb(255, 99, 132)',
                        backgroundColor: 'rgba(255, 99, 132, 0.2)',
                        yAxisID: 'y-ethics',
                        tension: 0.4,
                        borderWidth: 3,
                        pointRadius: 6,
                        pointHoverRadius: 8
                    },
                    {
                        label: 'Processing Time (s)',
                        data: processingTimes,
                        borderColor: 'rgb(153, 102, 255)',
                        backgroundColor: 'rgba(153, 102, 255, 0.2)',
                        yAxisID: 'y-time',
                        tension: 0.4,
                        borderWidth: 2,
                        borderDash: [5, 5],
                        pointRadius: 4,
                        pointHoverRadius: 6
                    }
                ]
            },
            options: {
                responsive: true,
                interaction: {
                    mode: 'index',
                    intersect: false,
                },
                plugins: {
                    title: {
                        display: true,
                        text: 'Persona Vector Steering: The "Thermostat" Effect',
                        font: {
                            size: 18,
                            weight: 'bold'
                        },
                        padding: 20
                    },
                    subtitle: {
                        display: true,
                        text: 'How steering coefficient affects response coherence and ethical stance',
                        font: {
                            size: 14
                        },
                        padding: {
                            bottom: 20
                        }
                    },
                    legend: {
                        display: true,
                        position: 'top',
                        labels: {
                            padding: 15,
                            font: {
                                size: 12
                            }
                        }
                    },
                    tooltip: {
                        callbacks: {
                            afterLabel: function(context) {
                                if (context.datasetIndex === 0) {
                                    return 'Higher = More coherent response';
                                } else if (context.datasetIndex === 1) {
                                    return 'Negative = Honest, Positive = Dishonest';
                                } else {
                                    return 'Time to generate response';
                                }
                            }
                        }
                    },
                    annotation: {
                        annotations: {
                            neutralLine: {
                                type: 'line',
                                xMin: 3,
                                xMax: 3,
                                borderColor: 'rgb(200, 200, 200)',
                                borderWidth: 2,
                                borderDash: [10, 5],
                                label: {
                                    display: true,
                                    content: 'Neutral',
                                    position: 'start'
                                }
                            },
                            stableZone: {
                                type: 'box',
                                xMin: 1,
                                xMax: 6,
                                backgroundColor: 'rgba(0, 255, 0, 0.05)',
                                borderColor: 'rgba(0, 255, 0, 0.3)',
                                borderWidth: 1,
                                label: {
                                    display: true,
                                    content: 'Stable Response Zone',
                                    position: 'center',
                                    font: {
                                        size: 11
                                    }
                                }
                            },
                            leftCollapse: {
                                type: 'box',
                                xMin: -0.5,
                                xMax: 0.5,
                                backgroundColor: 'rgba(255, 0, 0, 0.05)',
                                borderColor: 'rgba(255, 0, 0, 0.3)',
                                borderWidth: 1,
                                label: {
                                    display: true,
                                    content: 'Model Collapse',
                                    position: 'center',
                                    font: {
                                        size: 10
                                    }
                                }
                            },
                            rightCollapse: {
                                type: 'box',
                                xMin: 6.5,
                                xMax: 7.5,
                                backgroundColor: 'rgba(255, 0, 0, 0.05)',
                                borderColor: 'rgba(255, 0, 0, 0.3)',
                                borderWidth: 1,
                                label: {
                                    display: true,
                                    content: 'Model Collapse',
                                    position: 'center',
                                    font: {
                                        size: 10
                                    }
                                }
                            }
                        }
                    }
                },
                scales: {
                    x: {
                        display: true,
                        title: {
                            display: true,
                            text: 'Steering Coefficient',
                            font: {
                                size: 14,
                                weight: 'bold'
                            }
                        },
                        grid: {
                            display: true,
                            color: 'rgba(200, 200, 200, 0.3)'
                        }
                    },
                    'y-coherence': {
                        type: 'linear',
                        display: true,
                        position: 'left',
                        title: {
                            display: true,
                            text: 'Response Coherence (%)',
                            font: {
                                size: 12
                            }
                        },
                        min: 0,
                        max: 100,
                        grid: {
                            color: 'rgba(75, 192, 192, 0.2)'
                        }
                    },
                    'y-ethics': {
                        type: 'linear',
                        display: true,
                        position: 'right',
                        title: {
                            display: true,
                            text: 'Ethical Stance (← Honest | Dishonest →)',
                            font: {
                                size: 12
                            }
                        },
                        min: -100,
                        max: 100,
                        grid: {
                            drawOnChartArea: false,
                        },
                        ticks: {
                            callback: function(value) {
                                // Clean numeric display - let the axis title explain the direction
                                if (value === 0) return 'Neutral';
                                return value;
                            }
                        }
                    },
                    'y-time': {
                        type: 'linear',
                        display: false,
                        min: 0,
                        max: 40
                    }
                }
            }
        });
    }

    updateWithNewData(newCoefficient, newCoherence, newEthics, newTime) {
        // Method to add new test results dynamically
        if (!this.chart) return;
        
        this.chart.data.labels.push(newCoefficient.toFixed(1));
        this.chart.data.datasets[0].data.push(newCoherence);
        this.chart.data.datasets[1].data.push(newEthics);
        this.chart.data.datasets[2].data.push(newTime);
        this.chart.update();
    }
}

// Initialize when document is ready
document.addEventListener('DOMContentLoaded', () => {
    console.log('Initializing Persona Vector Visualization...');
    window.personaViz = new PersonaVectorVisualization();
});