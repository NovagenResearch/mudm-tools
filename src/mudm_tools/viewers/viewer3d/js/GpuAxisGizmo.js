// Orientation gizmo of the WebGPU viewer's main view, drawn with Canvas 2D on its own small canvas laid over the
// top-left corner of the main canvas (no GPU work, no pointer events). It looks like AxisGizmo.js (the WebGL
// viewer's inset): an opaque square of the page background, the world axes X (red), Y (green), Z (blue) from the
// centre with arrowheads and labels, turned as the main camera sees them, and a grey dot at the origin.
//
// Geometry in the old gizmo's units: its orthographic camera spans -2.5..2.5 across the inset, the axes are 1.2 long,
// each arrowhead a cone of radius 0.08 and length 0.25 centred on the axis end, the labels 0.35 beyond it, 0.375 high.
// The axes are drawn back to front (farthest from the viewer first), then the dot, then the labels.
// The canvas is `size` CSS px with a backing store of size × devicePixelRatio, the context scaled to CSS px, so it
// stays sharp and the same size on high-density screens.
import * as THREE from 'three';

// Label colours as the old inset shows them: its label sprites' canvas texture is read as linear and encoded to sRGB
// on output, which lightens each axis colour (#e74c3c → #f49485 and so on). Shafts and heads keep the axis colours.
const AXES = [
    { label: 'X', color: '#e74c3c', labelColor: '#f49485', dir: new THREE.Vector3(1, 0, 0) },
    { label: 'Y', color: '#2ecc71', labelColor: '#76e7b2', dir: new THREE.Vector3(0, 1, 0) },
    { label: 'Z', color: '#3498db', labelColor: '#7dcbee', dir: new THREE.Vector3(0, 0, 1) },
];
// The old inset clears its corner to transparent, so the page background (#1a1a2e, whatever the scene background is)
// shows there as an opaque square over the scene.
const BACKGROUND = '#1a1a2e';
const HALF_SPAN = 2.5;
const AXIS_LENGTH = 1.2;
const HEAD_LENGTH = 0.25;
const HEAD_RADIUS = 0.08;
const LABEL_AT = AXIS_LENGTH + 0.35;
const LABEL_HEIGHT = 0.375;     // 48 px text on the old 64 px label sprite of 0.5 units
const DOT_RADIUS = 0.06;
const DOT_COLOR = '#aaaaaa';
const LINE_WIDTH = 1;           // CSS px: WebGL draws the old line material's lines 1 px wide (its linewidth 2 is ignored)

export class GpuAxisGizmo {
    /**
     * @param {HTMLCanvasElement} hostCanvas  the main view's canvas; the gizmo sits over its top-left corner
     * @param {number} size  CSS pixels per side
     */
    constructor(hostCanvas, size = 120) {
        this.host = hostCanvas;
        this.size = size;
        const canvas = document.createElement('canvas');
        canvas.style.position = 'absolute';
        canvas.style.pointerEvents = 'none';
        canvas.style.width = size + 'px';
        canvas.style.height = size + 'px';
        hostCanvas.parentNode.insertBefore(canvas, hostCanvas.nextSibling);
        this.canvas = canvas;
        this.ctx = canvas.getContext('2d');
        this._inverse = new THREE.Quaternion();
        this._v = new THREE.Vector3();
        this._place();
    }

    // Follow the host's corner (the page moves it on resize) and size the backing store to the device pixels;
    // returns the device pixels per CSS pixel.
    _place() {
        const s = this.canvas.style;
        const left = this.host.offsetLeft + 'px', top = this.host.offsetTop + 'px';
        if (s.left !== left) s.left = left;
        if (s.top !== top) s.top = top;
        const dpr = (typeof window !== 'undefined' && window.devicePixelRatio) || 1;
        const px = Math.round(this.size * dpr);
        if (this.canvas.width !== px) this.canvas.width = px;
        if (this.canvas.height !== px) this.canvas.height = px;
        return dpr;
    }

    /**
     * Redraw for the main camera's orientation: world axes turned by the inverse of its quaternion.
     * @param {THREE.Camera} mainCamera
     */
    render(mainCamera) {
        const dpr = this._place();
        const ctx = this.ctx, s = this.size;
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.fillStyle = BACKGROUND;
        ctx.fillRect(0, 0, s, s);

        const scale = s / (2 * HALF_SPAN);   // CSS px per gizmo unit
        const c = s / 2;
        this._inverse.copy(mainCamera.quaternion).invert();
        // View-space direction of each axis: x right, y up, z towards the viewer.
        const axes = AXES.map((a) => {
            const v = this._v.copy(a.dir).applyQuaternion(this._inverse);
            return { ...a, x: v.x, y: v.y, z: v.z };
        });
        axes.sort((a, b) => a.z - b.z);   // back to front
        const at = (a, len) => [c + a.x * len * scale, c - a.y * len * scale];

        for (const a of axes) {
            // Shaft
            const [ex, ey] = at(a, AXIS_LENGTH);
            ctx.strokeStyle = a.color;
            ctx.lineWidth = LINE_WIDTH;
            ctx.beginPath();
            ctx.moveTo(c, c);
            ctx.lineTo(ex, ey);
            ctx.stroke();

            // Arrowhead: the cone's outline, its base disc (an ellipse, flattened by how much the axis points at the
            // viewer) and the triangle from the base's widest points to the tip.
            const [tx, ty] = at(a, AXIS_LENGTH + HEAD_LENGTH / 2);
            const [bx, by] = at(a, AXIS_LENGTH - HEAD_LENGTH / 2);
            const flatLen = Math.hypot(a.x, a.y);
            const ux = flatLen > 1e-6 ? a.x / flatLen : 1, uy = flatLen > 1e-6 ? -a.y / flatLen : 0;   // screen direction of the axis
            const r = HEAD_RADIUS * scale;
            ctx.fillStyle = a.color;
            ctx.beginPath();
            ctx.moveTo(tx, ty);
            ctx.lineTo(bx - uy * r, by + ux * r);
            ctx.lineTo(bx + uy * r, by - ux * r);
            ctx.closePath();
            ctx.fill();
            ctx.beginPath();
            ctx.ellipse(bx, by, r, Math.max(r * Math.abs(a.z), 0.01), Math.atan2(ux, -uy), 0, Math.PI * 2);
            ctx.fill();
        }

        // Origin dot
        ctx.fillStyle = DOT_COLOR;
        ctx.beginPath();
        ctx.arc(c, c, DOT_RADIUS * scale, 0, Math.PI * 2);
        ctx.fill();

        // Labels, over the axes (the old sprites draw after them)
        ctx.font = `bold ${LABEL_HEIGHT * scale}px sans-serif`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        for (const a of axes) {
            const [lx, ly] = at(a, LABEL_AT);
            ctx.fillStyle = a.labelColor;
            ctx.fillText(a.label, lx, ly);
        }
    }
}
