# Source release validation

Date: 2026-12-02. Input scope: generated synthetic features and noise images only. Historical participant data, model checkpoints and image workbooks were not loaded for these checks.

## Unit and boundary checks

Command: `python -B -m unittest discover -s tests -v`

Result: **10 tests passed**. Checks cover zero gradients for unknown cells, entirely unknown batches, invalid observations, transitive group splitting, leakage rejection, unknown-aware metric denominators, blank/ontology rejection, actual feature training and reload, train-only feature scaling, unobserved-head preservation, immutable run directories, initializer leakage, feature dimension/scaler/support-vector rejection, ROI path/byte-duplicate boundaries, and actual ConvNeXt frozen/final-stage parameter updates.

An independent bounded code review reproduced the feature dimension-broadcast and malformed support-vector defects in the initial draft. Both were fixed before release and covered by regression checks. The reviewer then confirmed the corrected boundary behavior, valid eighteen-output inference and unchanged unknown-output handling. The reviewer also exercised actual ConvNeXt optimizer updates and found changes restricted to the declared trainable stages.

## Executed command-line integration

The following flows were executed with newly generated temporary inputs:

- `split` produced three group-safe folds.
- `train --cv --loss bce` completed three independently initialized feature fits.
- `train --cv --loss asl` completed three independently initialized feature fits.
- `evaluate --fold 1` evaluated four held-out synthetic records.
- `infer --fold 1` returned eighteen scores per record, with the untrained target preserved as null.
- `smoke --convnext` completed actual train/evaluate/infer flows for both fixed features and ConvNeXt ROIs, with checkpoint reload maximum score difference **0.0**.

The CLI integration ran through subprocess calls to the public module entry point; it did not substitute direct calls for CLI parsing. Synthetic input and model artifacts were temporary and are not part of this source release.

## Scope of evidence

These checks establish portable source execution and the tested boundary behavior. They do not reproduce historical F1/AP, measure real-image accuracy, establish clinical validity, or certify all possible dependency versions and hardware. No pretrained download or external data transfer was used in the tests. Package installation and remote publication are separately verified by the release coordinator.

The retained historical evidence consists of 24 aggregate experiment rows and 18 selected-model label rows. The twenty-target qualitative protocol retains its approved criteria; only operational reviewer codes were generalized. Source hashes and transformation notes are in `SOURCE_PROVENANCE.json`. `RELEASE_MANIFEST.json` lists the public files explicitly and binds their hashes, excluding its own self-hash.
