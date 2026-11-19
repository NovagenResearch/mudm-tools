/**
 * Labels for feature properties, shared by the info panel, Color by and Filter by.
 *
 * A known field gets its label from DISPLAY_FIELDS (the info panel also shows known fields in this order);
 * any other key is humanized: underscores become spaces and each word starts with a capital.
 */

export const DISPLAY_FIELDS = [
    ['name', 'Name'],
    ['acronym', 'Acronym'],
    ['cell_type', 'Cell Type'],
    ['body_id', 'Body ID'],
    ['brain_regions', 'Brain Regions'],
    ['pre', 'Pre-synapses'],
    ['post', 'Post-synapses'],
    ['status', 'Status'],
    ['status_label', 'Status Label'],
    ['soma_radius', 'Soma Radius'],
    ['size_voxels', 'Size (voxels)'],
    ['volume_mm3', 'Volume (mm³)'],
    ['ccf_id', 'CCF ID'],
    ['parent_name', 'Parent'],
    ['vertex_count', 'Vertices'],
    ['face_count', 'Faces'],
    ['link', 'Link'],
];

// A Map, so a property named like an Object.prototype member (`constructor`) is not taken for a known field.
const LABELS = new Map(DISPLAY_FIELDS);

/** The label shown for a feature property `key`. */
export function fieldLabel(key) {
    return LABELS.get(key) ?? key.replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase());
}
