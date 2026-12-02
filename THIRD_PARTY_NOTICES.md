# Licensing and source notices

The integrated research source release is licensed under **GNU Affero General Public License, version 3 only (AGPL-3.0-only)**. The complete license is in `LICENSE`. This release must not be represented as MIT-licensed.

The local training loss, class weighting, final-stage ConvNeXt adaptation and unknown-row restoration code were developed in the TongueDiagnosis-derived local research project and adapted here. `SOURCE_PROVENANCE.json` records original source hashes and the changed behavior. Original function bodies for masked BCE, weighted masked ASL and positive weights are retained. New manifest validation, grouped splitting, CLI and synthetic tests are part of this AGPL release.

| Upstream | License / role | Release treatment |
|---|---|---|
| [TongueDiagnosis](https://github.com/TonguePicture-SKaRD/TongueDiagnosis), revision `0e8ecca688738ce627cdf47a0fc946bceb923859` | AGPL version 3; historical upstream project | Full AGPL text retained in `LICENSE`; source lineage documented |
| [YOLOv5 v7.0](https://github.com/ultralytics/yolov5/tree/v7.0) | GPL version 3; historical tongue detector dependency | Full source-snapshot license retained in `licenses/YOLOv5-GPL-3.0.txt`; detector source and weights are not bundled |
| [torchvision 0.22.1](https://github.com/pytorch/vision/tree/v0.22.1) | BSD 3-Clause; runtime ConvNeXt implementation | Installed dependency; original notice and license retained in `licenses/torchvision-BSD-3-Clause.txt` |
| [Standard DINOv2](https://github.com/facebookresearch/dinov2), revision `7764ea0f912e53c92e82eb78a2a1631e92725fc8` | Apache 2.0 for the standard historical backbone code | License retained in `licenses/DINOv2-Apache-2.0.txt`; no DINO source/weights or feature extractor bundled |
| [Segment Anything](https://github.com/facebookresearch/segment-anything) | Apache 2.0; historical segmentation code | License retained in `licenses/SAM-Apache-2.0.txt`; no SAM source or weights bundled |

These license files preserve the actual local upstream snapshots. The DINO entry applies to standard DINOv2, not every later specialized model in the upstream repository. The AGPL designation does not replace applicable third-party notices. PyTorch, NumPy, Pillow and scikit-learn are installed dependencies under their own licenses, distributed by their respective maintainers.

No datasets, model weights or pretrained features are distributed. Dataset access restrictions, image consent, data licenses, pretrained initialization terms and weight redistribution permissions are separate from source-code licensing. A code license must not be used as evidence that any clinical dataset or downloaded checkpoint may be republished. Historical model inference additionally depended on separately acquired detector assets; their absence is intentional in this source-only release.
