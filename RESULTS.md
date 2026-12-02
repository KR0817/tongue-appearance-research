# Historical aggregate results

The two CSV files contain aggregate experimental results only. The source inventory was assembled on 2026-12-02. Private filesystem locators, reviewer operational codes and individual participant references were removed. Source artifact identities and SHA-256 values remain in `SOURCE_PROVENANCE.json` for local provenance reconciliation.

| Comparison | Targets | Population | Macro-F1 | Macro AP |
|---|---:|---|---:|---:|
| Selected ConvNeXt and fresh BCE | 18 | 127 repeatedly used development participants | 0.553487 | 0.573046 |
| ASL retraining | 18 | Same development cohort | 0.522891 | 0.567938 |
| Frozen DINO baseline | 18 | Same development cohort | 0.522787 | 0.536659 |
| Existing-pool SSL | 18 | Same development cohort | 0.538563 | 0.565376 |
| Expanded-pool SSL | 18 | Same development cohort | 0.530291 | 0.555675 |

All 24 inventoried rows remain in `results/experiments.csv`, including earlier 13-, 14-, 19- and 22-target experiments. Those rows have different target scopes, stages or populations and must not be ranked as one interchangeable benchmark. The nineteen-target ResNet was projected to eighteen targets; this projection was not a new eighteen-target fit. Clinical-record reference semantics remain distinct from the later independent image review protocol.

The same selected eighteen-target model has development micro-F1 0.594839. The historical public22 ResNet internal test used 401 images and achieved macro-F1 0.622953, but participant independence was unverified and its ontology differs. The 48 selected public images used sparse assisted review: 463 of 960 twenty-target cells were reviewed, with 427 observed cells entering the eighteen-target evaluation. This subset is excluded from training and does not establish representative external accuracy or independent expert consensus.

The 127-participant identity/linkage confirmation is a later provenance update. It does not undo repeated development use, establish independent image-level adjudication for every historical clinical-record field, or turn an inspected cohort into an untouched external holdout. Historical similarity components numbered 75 and are not participant counts.

The released twenty-target qualitative protocol was confirmed by the responsible investigator. Its color, extent and single-image fluid criteria remain qualitative. The protocol is not a claim of published expert consensus or validated clinical utility. The added white-foam and red-tip labels require new annotations and separate model training before they can be reported as learned outputs.

No historical model fit, new clinical validation or confidence interval was recomputed for this source release. Synthetic tests and installation checks establish code execution, while the supplied aggregate tables preserve the historical measurements.
