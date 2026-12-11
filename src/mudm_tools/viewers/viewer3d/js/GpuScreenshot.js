// Screenshot of the WebGPU viewer: main.js's takeScreenshot composition (the main view, the scale bar and the
// attribution label drawn onto a 2D canvas, saved as mudm-<timestamp>.png). A WebGPU canvas keeps its picture only
// until the task that drew it ends, so the caller draws a frame right before saveScreenshot() and nothing here awaits.
// The overlays are scaled by the canvas's device pixels per CSS pixel (main.js reads three's pixel ratio there, which
// its renderer leaves at 1 while sizing the canvas by hand, so its overlays come out too small on a HiDPI screen).

/** Word-wrap `text` into lines no wider than maxW (ctx.font must be set); over-long words are broken by characters. */
export function wrapText(ctx, text, maxW) {
    const lines = [];
    let cur = '';
    for (const word of text.split(/\s+/).filter(Boolean)) {
        const trial = cur ? cur + ' ' + word : word;
        if (ctx.measureText(trial).width <= maxW) { cur = trial; continue; }
        if (cur) { lines.push(cur); cur = ''; }
        if (ctx.measureText(word).width <= maxW) { cur = word; continue; }
        for (const ch of word) {
            if (cur && ctx.measureText(cur + ch).width > maxW) { lines.push(cur); cur = ''; }
            cur += ch;
        }
    }
    if (cur) lines.push(cur);
    return lines;
}

/**
 * Compose `srcCanvas` (just drawn, in this task) with the scale bar (#scale-bar) and the attribution label
 * (attributionEl, when shown) and download it. pixelRatio: device pixels of srcCanvas per CSS pixel.
 */
export function saveScreenshot(srcCanvas, { pixelRatio = 1, attributionEl = null } = {}) {
    const w = srcCanvas.width;
    const h = srcCanvas.height;
    const dpr = pixelRatio;

    // Create compositing canvas
    const tmpCanvas = document.createElement('canvas');
    tmpCanvas.width = w;
    tmpCanvas.height = h;
    const ctx = tmpCanvas.getContext('2d');

    // Draw 3D render
    ctx.drawImage(srcCanvas, 0, 0);

    // Composite scale bar
    const scaleBarLine = document.querySelector('#scale-bar .scale-bar-line');
    const scaleBarLabel = document.querySelector('#scale-bar .scale-bar-label');
    if (scaleBarLine && scaleBarLabel) {
        const barPx = scaleBarLine.offsetWidth;
        const labelText = scaleBarLabel.textContent;
        const x = 16 * dpr;
        const y = h - 40 * dpr;

        // Bar line
        ctx.fillStyle = 'rgba(255, 255, 255, 0.85)';
        ctx.fillRect(x, y, barPx * dpr, 3 * dpr);
        // End caps
        ctx.fillRect(x, y - 4 * dpr, 2 * dpr, 11 * dpr);
        ctx.fillRect(x + barPx * dpr - 2 * dpr, y - 4 * dpr, 2 * dpr, 11 * dpr);

        // Label
        ctx.font = `${12 * dpr}px system-ui, sans-serif`;
        ctx.textAlign = 'center';
        ctx.shadowColor = 'rgba(0, 0, 0, 0.8)';
        ctx.shadowBlur = 3 * dpr;
        ctx.fillText(labelText, x + barPx * dpr / 2, y + 18 * dpr);
        ctx.shadowBlur = 0;
    }

    // Composite attribution label (bottom-right, word-wrapped like the DOM label)
    if (attributionEl && !attributionEl.hidden && attributionEl.textContent) {
        ctx.font = `${12 * dpr}px system-ui, sans-serif`;
        const padX = 8 * dpr;
        const maxW = Math.min(w - 24 * dpr, 0.4 * window.innerWidth * dpr);
        const lines = wrapText(ctx, attributionEl.textContent, Math.max(maxW - 2 * padX, 20 * dpr));
        const lineH = 16 * dpr;
        const bh = lines.length * lineH + 8 * dpr;
        let tw = 0;
        for (const ln of lines) tw = Math.max(tw, ctx.measureText(ln).width);
        const bw = tw + 2 * padX;
        const bx = Math.max(12 * dpr, w - bw - 12 * dpr);
        const by = Math.max(0, h - bh - 12 * dpr);
        ctx.fillStyle = 'rgba(0, 0, 0, 0.55)';
        ctx.fillRect(bx, by, bw, bh);
        ctx.fillStyle = '#fff';
        ctx.textAlign = 'left';
        ctx.textBaseline = 'middle';
        lines.forEach((ln, i) => ctx.fillText(ln, bx + padX, by + 4 * dpr + lineH * (i + 0.5)));
        ctx.textBaseline = 'alphabetic';
    }

    // Download
    const link = document.createElement('a');
    const timestamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
    link.download = `mudm-${timestamp}.png`;
    link.href = tmpCanvas.toDataURL('image/png');
    link.click();
}
