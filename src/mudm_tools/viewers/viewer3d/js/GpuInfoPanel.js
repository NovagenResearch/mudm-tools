// Property card of the WebGPU viewer: InfoPanel (unchanged) with the click resolved by a GPU pick instead of a
// ray cast. The card itself (title, rows, link rule) is InfoPanel._showPanel.
import { InfoPanel } from './InfoPanel.js';

export class GpuInfoPanel extends InfoPanel {
    /**
     * pickAt(clientX, clientY) → Promise<string | null>: the feature name under that point of the canvas.
     * propsFor(name) → the feature's properties object, or null.
     */
    constructor(canvas, { pickAt, propsFor }) {
        super(null, null, canvas);   // InfoPanel's camera and scene are for its own ray cast, not used here
        this._pickAt = pickAt;
        this._propsFor = propsFor;
        this._clicks = 0;            // number of the latest click; an earlier click's late answer is dropped
    }

    _onClick(event) {
        // A drag that ends on the canvas still fires 'click': ignore clicks that moved since the press.
        if (this._downX !== null &&
            Math.hypot(event.clientX - this._downX, event.clientY - this._downY) > 4) return;
        // Ignore clicks on the card itself.
        if (this.panel.contains(event.target)) return;

        const click = ++this._clicks;
        this._pickAt(event.clientX, event.clientY).then((name) => {
            if (click !== this._clicks) return;
            const props = name ? this._propsFor(name) : null;
            if (props) this._showPanel(props);
            else this.panel.style.display = 'none';
        }).catch((err) => console.error('Pick failed:', err));
    }
}
