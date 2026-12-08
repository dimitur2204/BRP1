# data/

Created by the pipeline and never committed: the files hold one row per NLST participant,
and the repository is public. Regenerate them in this order (commands in the top-level README):

| path | made by | content |
|---|---|---|
| `external/nlst_780/` | download (docs/design/01, section 6) | public TCIA IDC-780 NLST clinical package (`prsn` table) |
| `candidates.csv` | `lungcancer.cohort.s1_candidates` | baseline CTs with lung masks, outcome, covariates |
| `cache/lungs_u8.npy`, `cache/lungs_index.csv` | `lungcancer.cohort.s2_preprocess` | 2.5 mm uint8 lung volumes (~39 GB) + QC per row |
| `cache/lungs_1p4mm_u8.npy` | `s2_preprocess --input sybil` | the same at Sybil's 1.4 x 1.4 x 2.5 mm grid |
| `cohort.csv` | `lungcancer.cohort.s3_cohort` | **the training/evaluation cohort**: pid, cache row, split, time, event, covariates, QC |
| `rounds_cohort.csv`, `ssl_scans.csv`, `cache/rounds_u8.npy` | `cohort.s14_rounds_cohort`, `cohort.s7_ssl_cache` | later screening rounds (yr1/yr2) |
| `embeddings/` | `foundation/`, `anomaly/` stages | frozen-encoder features, write-once with provenance sidecars |

Aggregate summaries of these files (attrition, split sizes, mask-selection balance) are in
`results/cohort/`.
