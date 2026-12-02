# Manifest and model contract

`schema_version` is 1. `labels` must be the exact ordered list of eighteen IDs from `tongue_research/labels18.json`. The following is an illustrative synthetic record, not participant data:

```json
{
  "schema_version": 1,
  "labels": ["light_red", "red_crimson", "dark_purple_stasis_composite", "white_coating", "yellow_coating", "thick_coating", "thin_coating", "greasy_coating", "dry_coating", "peeled_coating", "no_coating", "tail_trace_sign", "normal_shape", "enlarged", "thin_body", "tooth_marks", "cracks", "reduced_fluids"],
  "input_kind": "features",
  "feature_extractor_id": "synthetic-example-v1",
  "samples": [{
    "id": "synthetic-example",
    "group_id": "synthetic-group",
    "participant_id": "synthetic-person",
    "duplicate_group": "synthetic-duplicate-component",
    "fold": 1,
    "features": [0.1, -0.2, 0.3],
    "targets": [1, 0, null, 0, 0, null, 1, 0, null, 0, 0, null, 0, 0, 0, 1, 0, null]
  }]
}
```

A usable study needs several independent groups and populated folds. IDs are arbitrary globally namespaced pseudonyms assigned locally. Required fields are `id`, `group_id`, and `targets` for train/evaluate. Targets are exactly integer 0, integer 1 or JSON null. Missing target arrays are permitted only for inference. Empty strings, booleans and other numeric values are rejected. The single historical source's blank-to-zero convention is not applied here.

`participant_id` and `duplicate_group` should be supplied whenever known. Multiple visits from the same participant must use the same participant ID. The `group_id` must cover any remaining known dependence; an unknown participant identity is not established by a unique filename. The split command joins all declared participant/group/duplicate links transitively and assigns complete components to folds with greedy sample-count balancing and a fixed seed. This does not perform label stratification or verify clinical independence. Training rejects any declared linked component that crosses supplied folds. Use a separately frozen split for established studies rather than generating a new split during every comparison.

For ROI images set `input_kind` to `roi_images`, add `preprocessing: "prepared_roi_white_pad_v1"`, and replace each `features` array with `image: "roi/example.png"`. Images must be relative files within the manifest directory. An optional `content_sha256` is checked against file bytes; the loader computes the actual byte hash and includes it in grouping even when it was omitted. Exact byte duplicates are therefore held together. Re-encoded copies, near duplicates and shared participants require separately supplied duplicate/participant linkage. No detector, segmentation or automatic identity resolution is performed.

The ROI loader applies EXIF orientation, composites alpha onto white, pads to a square with white, resizes bilinearly to the configured size and normalizes with ImageNet mean/std. Training additionally applies horizontal flips and rotation up to eight degrees. This named portable preprocessing revision differs from historical detector-cached ROI creation. An ROI must be at least sixteen pixels on each axis and at most 25 million pixels. Inputs are decoded only locally. Inference accepts the same ROI contract used by its model.

Feature vectors must have one common nonzero dimension and finite values. Record a specific encoder/version/preprocessing identity in `feature_extractor_id`; the same value is required for training, staged initialization and inference. The tool does not verify how features were acquired or prevent a caller from misrepresenting this identity.

Checkpoints store the ordered ontology, architecture kind, learned tensors, preprocessing/configuration, observed target counts, input/initializer hashes and hashed training linkage keys. `torch.load(..., weights_only=True)` is used. Load only research checkpoints from a trusted source. Existing run directories and JSON output files are not overwritten. Evaluation selects the requested fold and refuses any overlap with recorded training or inherited initializer linkage. This mechanical guard cannot establish an independent external cohort.

`public_index` in the shipped label metadata preserves the historical zero-based exact mapping to a separate 22-label public ontology. A null index means no direct mapping; it is not a negative label. This package does not automatically map arbitrary public datasets. The caller supplies only protocol-compatible human references and preserves unknown masks.
