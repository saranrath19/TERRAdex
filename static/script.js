document.addEventListener('DOMContentLoaded', () => {
  const form = document.getElementById('cropForm');
  const phSlider = document.getElementById('ph');
  const phValue = document.getElementById('phValue');
  const phCategory = document.getElementById('phCategory');
  const predictBtn = document.getElementById('predictBtn');
  const latencyBadge = document.getElementById('latencyBadge');

  const emptyState = document.getElementById('emptyState');
  const resultsContainer = document.getElementById('resultsContainer');
  const bestCropName = document.getElementById('bestCropName');
  const bestSeason = document.getElementById('bestSeason');
  const bestConfidence = document.getElementById('bestConfidence');
  const bestCropNotes = document.getElementById('bestCropNotes');
  const inputSummaryStrip = document.getElementById('inputSummaryStrip');
  const barsContainer = document.getElementById('barsContainer');

  // Regional Field Presets for quick demoing
  const PRESETS = {
    monsoon_rice: { soil_type: 'Alluvial', N: 85, P: 45, K: 40, ph: 6.4, temperature: 24.5, humidity: 82.0, rainfall: 225.0 },
    deccan_cotton: { soil_type: 'Black', N: 118, P: 46, K: 20, ph: 7.2, temperature: 24.0, humidity: 78.0, rainfall: 80.0 },
    winter_rabi: { soil_type: 'Loamy', N: 38, P: 68, K: 78, ph: 7.3, temperature: 18.5, humidity: 18.0, rainfall: 75.0 },
    highland_coffee: { soil_type: 'Red', N: 102, P: 28, K: 30, ph: 6.2, temperature: 25.0, humidity: 60.0, rainfall: 165.0 }
  };

  function updatePhUI(val) {
    const num = parseFloat(val);
    phValue.textContent = `pH ${num.toFixed(1)}`;
    if (num < 5.5) phCategory.textContent = 'Strongly Acidic';
    else if (num < 6.8) phCategory.textContent = 'Slightly Acidic';
    else if (num <= 7.3) phCategory.textContent = 'Neutral';
    else phCategory.textContent = 'Alkaline';
  }

  phSlider.addEventListener('input', () => updatePhUI(phSlider.value));

  // Preset chip handlers
  document.querySelectorAll('.preset-chip').forEach((chip) => {
    chip.addEventListener('click', () => {
      document.querySelectorAll('.preset-chip').forEach((c) => c.classList.remove('active'));
      chip.classList.add('active');

      const data = PRESETS[chip.dataset.preset];
      if (!data) return;

      document.getElementById('soil_type').value = data.soil_type;
      document.getElementById('N').value = data.N;
      document.getElementById('P').value = data.P;
      document.getElementById('K').value = data.K;
      phSlider.value = data.ph;
      updatePhUI(data.ph);
      document.getElementById('temperature').value = data.temperature;
      document.getElementById('humidity').value = data.humidity;
      document.getElementById('rainfall').value = data.rainfall;
    });
  });

  form.addEventListener('submit', async (e) => {
    e.preventDefault();

    const originalText = predictBtn.innerHTML;
    predictBtn.disabled = true;
    predictBtn.innerHTML = '<span>Computing Softmax Probabilities...</span>';

    const payload = {
      soil_type: document.getElementById('soil_type').value,
      N: parseFloat(document.getElementById('N').value),
      P: parseFloat(document.getElementById('P').value),
      K: parseFloat(document.getElementById('K').value),
      ph: parseFloat(phSlider.value),
      temperature: parseFloat(document.getElementById('temperature').value),
      humidity: parseFloat(document.getElementById('humidity').value),
      rainfall: parseFloat(document.getElementById('rainfall').value)
    };

    const t0 = performance.now();

    try {
      const response = await fetch('/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });

      const data = await response.json();
      const elapsed = (performance.now() - t0).toFixed(1);

      if (data.status === 'success') {
        latencyBadge.textContent = `Inference: ${elapsed} ms`;
        latencyBadge.classList.remove('hidden');
        renderPredictions(data.predictions, payload);
      } else {
        alert('Classification Error: ' + data.message);
      }
    } catch (err) {
      alert('Cannot reach Flask server on port 5000.');
      console.error(err);
    } finally {
      predictBtn.disabled = false;
      predictBtn.innerHTML = originalText;
    }
  });

  function renderPredictions(predictions, payload) {
    emptyState.classList.add('hidden');
    resultsContainer.classList.remove('hidden');

    const top = predictions[0];
    bestCropName.textContent = top.crop;
    bestSeason.textContent = top.season;
    bestConfidence.textContent = `${top.confidence.toFixed(1)}% match`;
    bestCropNotes.textContent = top.notes;
    inputSummaryStrip.textContent =
      `Sample: ${payload.soil_type} | N:${payload.N} P:${payload.P} K:${payload.K} | pH ${payload.ph} | ${payload.temperature}°C, ${payload.rainfall}mm`;

    barsContainer.innerHTML = '';
    predictions.forEach((item) => {
      const row = document.createElement('div');
      row.className = 'dist-item';
      row.innerHTML = `
        <div class="dist-meta">
          <div>
            <span class="dist-crop">${item.crop}</span>
            <span class="dist-season">${item.season}</span>
          </div>
          <span class="dist-score">${item.confidence.toFixed(2)}%</span>
        </div>
        <div class="bar-track">
          <div class="bar-fill" style="width: 0%"></div>
        </div>
      `;
      barsContainer.appendChild(row);

      requestAnimationFrame(() => {
        row.querySelector('.bar-fill').style.width = `${Math.max(item.confidence, 1.5)}%`;
      });
    });
  }
});