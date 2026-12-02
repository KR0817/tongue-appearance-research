# Tongue appearance research

Portable research source for eighteen tongue-appearance targets, with masked-label ConvNeXt-Tiny training, a fixed-feature linear baseline, grouped cross-validation, evaluation and local inference. This release contains code, an approved qualitative twenty-target review protocol, and aggregate historical results. It contains no photographs, individual clinical records, participant mappings, checkpoints or sample predictions.

[中文快速开始](QUICKSTART_zh.md) · [Data contract](DATA_CONTRACT.md) · [Provenance](SOURCE_PROVENANCE.json) · [Licensing](THIRD_PARTY_NOTICES.md)

## Scope

The historical selected eighteen-target ConvNeXt achieved development pooled out-of-fold macro-F1 **0.553487** and macro AP **0.573046** on 127 confirmed participants. The cohort was repeatedly used for model development. Identity confirmation does not make it an untouched external test. The public twenty-two-label task has a different ontology; its scores cannot be compared as the same task. The selected public48 subset has sparse assisted references and is not representative external validation.

The twenty-target qualitative protocol adds `white_foam` and `red_tip`. These two targets are **not trained outputs**. This implementation rejects manifests that change the ordered eighteen-target ontology. Original merged and narrow label meanings remain intact. In particular, the dark/purple/stasis composite is one output and greasy coating is not relabeled as rotten coating.

This is a portable adaptation, not a complete historical reproduction. The synthetic tests verify execution only. Historical private inputs, precise detector outputs, frozen folds, initializers, GPU/runtime settings and archived checkpoints are not distributed. The historical deployment used tongue detection/ROI preprocessing involving TongueDiagnosis and YOLOv5; this package accepts **already prepared tongue ROIs** and does not detect tongues or screen arbitrary photos. DINOv2 extraction, SAM, SSL pretraining, the original DINO prior-shrinkage solver and the historical web app are not bundled. Fixed features exported from a separately documented encoder can be used by the linear baseline.

## Install and verify

Python 3.10 or later is required. Tested locally with Python 3.12, torch 2.7.1, torchvision 0.22.1, NumPy 1.26.4, Pillow 11.3.0 and scikit-learn 1.7.2. Use compatible torch/torchvision builds for your CPU or CUDA environment; package constraints are compatibility ranges, not a lockfile.

```sh
uv venv
uv pip install .
uv run --no-project python -m unittest discover -s tests -v
uv run --no-project tongue-research smoke --convnext
```

The smoke command creates random features and geometric noise images inside a temporary directory, trains actual heads/ConvNeXt, checks reload agreement, evaluates a held-out fold and runs inference. Synthetic images and generated weights are removed with the temporary directory. No pretrained asset or network access is used by training or smoke commands. Installation may require network access unless dependencies are already available locally.

## Run a study

Prepare a JSON manifest according to [DATA_CONTRACT.md](DATA_CONTRACT.md), with the exact label order from `tongue_research/labels18.json`. Preserve unknown values as `null`. Establish globally consistent participant and duplicate-component identifiers before splitting. Image directories stay outside the repository.

```sh
tongue-research split study/manifest.json study/grouped.json --folds 5
tongue-research train study/grouped.json runs/bce --cv --initializer assets/convnext_tiny.pt --device cuda
tongue-research train study/grouped.json runs/asl --cv --initializer assets/convnext_tiny.pt --loss asl --device cuda
tongue-research evaluate study/grouped.json runs/bce/fold-1/model.pt runs/fold1_evaluation.json --fold 1
tongue-research infer study/grouped.json runs/bce/fold-1/model.pt runs/fold1_predictions.json --fold 1
```

The initializer is an independently acquired local official torchvision ConvNeXt-Tiny ImageNet state dictionary. Omitting it starts from random weights, which is useful for execution checks but does not reproduce the historical initialization. Nothing is downloaded automatically. To fit a public-only checkpoint and then adapt on a separate local manifest:

```sh
tongue-research train public/grouped.json runs/public --final --initializer assets/convnext_tiny.pt --epochs 5 --warmup-epochs 1
tongue-research train local/grouped.json runs/local --cv --initial-checkpoint runs/public/model.pt
```

Supply only the eligible public training partition to the first command. Its `--final` report is training fit, not validation. Maintain public validation/test, initializer exposure and cross-source duplicate boundaries in the study manifest and provenance. The staged fit rejects declared held-out linkage already present in its initializer. Automated checks cannot recover missing participant links or undisclosed pretrained exposure.

`--freeze-features` keeps the entire ConvNeXt feature extractor frozen and fits its classifier. Without it, the classifier warms up for three epochs and only the final feature stage is then adapted. Default settings use 15 epochs, fixed threshold 0.45, batch size 8, head learning rate 0.0003, last-stage learning rate 0.00001 and weight decay 0.001. The release uses full precision; it does not reproduce every historical AMP or cached-ROI detail. `--loss asl` uses the historical weighted masked asymmetric loss (negative gamma 4, positive gamma 0, negative clip 0.05, detached focal weights). Both losses use train-only capped square-root negative/positive class weights.

For fixed features use `input_kind: "features"` and an explicit `feature_extractor_id`. Feature scaling is fit only on the training subset and stored in the checkpoint. The linear AdamW baseline is a new portable option, not the historical DINO optimization. A staged feature fit retains the initializer's scaler and requires the same extractor ID.

## Outputs and safeguards

- Every fit writes `model.pt` and `report.json` into a new directory; existing run directories are refused. Reports record settings, environment, class weights, observed counts, source/checkpoint hashes and reload agreement.
- `--cv` fits each fold independently from the requested initializer and writes pooled `oof_metrics.json`. A final fit uses `--final` explicitly and is separate from cross-validation.
- Evaluation checks input/label contracts and rejects declared training or initializer linkage. Inference may run on previously seen inputs; its scores are not an accuracy estimate.
- Unknown cells contribute no loss or metric. Completely unobserved output-head rows are restored after AdamW steps; inference returns `null` for outputs never observed in the current fit or initializer.
- Macro-F1 averages labels with at least one evaluated observation, using F1 zero when its denominator is zero. AP is `null` when no observed positives exist and is excluded from macro AP. Denominators are reported. The threshold is fixed, not tuned by this tool.
- Metrics are descriptive point estimates. This portable release does not calculate confidence intervals or assert clinical utility. Preserve acquisition, annotation, participant, visit, duplicate, source-split and initializer provenance before inference about generalization.

Locally generated checkpoints, manifests, predictions and link hashes remain potentially sensitive. Keep them outside this source repository. Hashing an identifier is not anonymization. The software implements research appearance recognition and makes no disease or treatment recommendations.

## Historical aggregate evidence

`results/experiments.csv` retains all 24 inventoried experiment rows, including negative findings. `results/selected18_per_label.csv` retains all eighteen confusion tables and metrics for the selected model. `results/data_summary.json` records aggregate annotation status. These are retained historical results, not outputs regenerated by the synthetic smoke test. [RESULTS.md](RESULTS.md) explains comparison limits.

## License

Released under **GNU AGPL version 3 only**, with the full text in [LICENSE](LICENSE). Upstream notices are preserved in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and `licenses/`. Code licensing does not grant dataset access, consent or model-weight redistribution rights. No datasets or weights are included.
