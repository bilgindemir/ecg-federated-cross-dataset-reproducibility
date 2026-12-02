# Five-partition INCART sensitivity analysis

Supplementary Tables S2–S6 report the repeat of the D2 experiment across five INCART patient partitions. PTB-XL uses the same patient folds in all five runs of a given optimizer and seed. The primary ten-seed experiment and its canonical INCART assignment are documented in the [manuscript table index](../../docs/TABLES.md).

## Supplementary tables

| Table | Contents | Publication | Numerical data |
|---|---|---|---|
| S2 | INCART patient IDs, recording and window counts, and class distribution for each split | [PDF](supplementary/publication_v1/Supplementary_Table_S2.pdf) · [LaTeX](supplementary/publication_v1/Supplementary_Table_S2.tex) | [15 rows](supplementary/Supplementary_Table_S2.csv) |
| S3 | Partition-level ROC-AUC, PR-AUC, fixed and tuned MCC, and Brier score over three seeds | [PDF](supplementary/publication_v1/Supplementary_Table_S3.pdf) · [LaTeX](supplementary/publication_v1/Supplementary_Table_S3.tex) | [40 rows](supplementary/Supplementary_Table_S3.csv) |
| S4 | Comparison with the canonical ten-seed results and the matched seeds 0–2 | [PDF](supplementary/publication_v1/Supplementary_Table_S4.pdf) · [LaTeX](supplementary/publication_v1/Supplementary_Table_S4.tex) | [48 rows](supplementary/Supplementary_Table_S4.csv) |
| S5 | Paired optimizer differences, ranks, and influence of omitting each partition | [PDF](supplementary/publication_v1/Supplementary_Table_S5.pdf) · [LaTeX](supplementary/publication_v1/Supplementary_Table_S5.tex) | [Paired contrasts](supplementary/Supplementary_Table_S5A.csv) · [Ranks](supplementary/Supplementary_Table_S5B.csv) · [Influence](supplementary/Supplementary_Table_S5C.csv) · [Per-partition details](supplementary/Supplementary_Table_S5C_partition_details.csv) |
| S6 | Transfer of validation-selected thresholds to test MCC and the frequency of saturated test probabilities | [PDF](supplementary/publication_v1/Supplementary_Table_S6.pdf) · [LaTeX](supplementary/publication_v1/Supplementary_Table_S6.tex) | [Threshold transfer](supplementary/Supplementary_Table_S6A.csv) · [Saturation](supplementary/Supplementary_Table_S6B.csv) · [Per-seed details](supplementary/Supplementary_Table_S6B_seed_details.csv) · [Per-partition details](supplementary/Supplementary_Table_S6B_partition_details.csv) |

The five documents report 279 rows across eight panels. The three detail CSVs supply a further 460 rows, giving 739 rows across the 11 CSVs. S6B stores fractions in the CSVs and displays percentages in the PDF. PR-AUC denotes average precision.

## Design and aggregation

The [patient groups](patient_groups.json) are authoritative. With groups numbered 0–4, partition `i` tests on group `i`, uses group `(i + 1) % 5` for validation, and trains on the other three. Each of the 32 INCART patients appears exactly once in test and once in validation across the five configurations. The [partition audit](partition_audit.csv) gives patient, recording, window and class counts. The [client audit](client_audit.csv) gives the training distribution for all four clients.

The [run plan](run_plan.json) contains the full settings for FedAvg, FedAvgM, FedProx and FedAdam at seeds 0, 1 and 2. All 60 runs completed 20 communication rounds. The [training record](training_progress_final.csv) identifies the run for each partition, optimizer and seed. Absolute paths in original provenance files identify the study workspace. Use the run ID and data ID to locate the repository copies.

Checkpoint selection uses the mean of the two domain validation ROC-AUCs. The [120 validation thresholds](stage3/validation_thresholds.csv) are indexed by run and domain. The [240 held-out D2 result rows](stage3/d2_test_results.csv) cover the fixed threshold of 0.5 and the corresponding validation-selected threshold. Partition summaries average the three seeds first. Between-partition standard deviations use the five partition means.

As a numerical check, the five-partition INCART ROC-AUC means (sample SD across partition means) are 0.7240 (0.0997) for FedAvg, 0.7213 (0.1128) for FedAvgM, 0.7668 (0.1095) for FedProx, and 0.7748 (0.1187) for FedAdam. Both canonical comparisons are in [S4](supplementary/Supplementary_Table_S4.csv).

## Verify the archived results

From the repository root, run either check with Python 3.10 or later. Both use the standard library and work offline on a CPU.

```bash
python scripts/verify_order23.py
python scripts/verify_order23.py --evidence
```

The first command checks all 25 source SHA-256 values, the 11 CSV fingerprints and row counts, the five LaTeX and five PDF fingerprints, every printed table row, the patient rotation, run coverage and threshold transfer. The second also checks every member of the 65 evidence archives against the [file inventory](evidence_inventory.csv). It compares the prediction, threshold and selected-checkpoint bytes with hashes recorded during the experiment and checks the 20-round histories against the selected rounds. Reading the checkpoint bytes for verification uses no model deserialization.

The original run configurations all record a Tesla T4, Python 3.13.16, PyTorch 2.14.1+cu130, CUDA 13.0, NumPy 2.4.6 and pandas 2.2.3. The ZIP archives occupy approximately 55 MiB in total.

To reconstruct the five LaTeX documents from the frozen CSVs and check them byte-for-byte, run `python scripts/build_order23_publication.py`. Add `--output-dir work/order23-tex` to save the sources to a new directory.

To typeset the supplementary documents, run the following from the repository root in a POSIX shell with `pdflatex` installed. The two passes resolve the multipage table widths.

```bash
mkdir -p work/order23-pdf
for table in reference/order23/supplementary/publication_v1/*.tex; do
  pdflatex -halt-on-error -interaction=nonstopmode -output-directory=work/order23-pdf "$table" || exit 1
  pdflatex -halt-on-error -interaction=nonstopmode -output-directory=work/order23-pdf "$table" || exit 1
done
```

The publication inventory identifies the original PDF bytes. TeX builds can differ in embedded metadata. Comparing page counts and `pdftotext -layout` output checks the rebuilt documents against the original text and pagination.

## Evidence and provenance

| Location | Contents |
|---|---|
| [Training source](code/ecg_revision_order23) | The 12 Python files in the experiment's recorded code fingerprint, including the adapter that maps canonical D2 windows to each patient partition. |
| [Partition archives](evidence/manifests) | One ZIP per data ID containing the original recording manifest, three window indices and the partition provenance. |
| [Run archives](evidence/runs) | One ZIP per run ID containing the settings, 20-round history, completion record, validation-selected and final checkpoints, two validation-threshold records, held-out window predictions and test-result JSON. |
| [Evaluation and statistical outputs](stage3) | Full-precision run, partition, optimizer-contrast, ranking, threshold-transfer and canonical-comparison data used in the supplement. |
| [Source inventory](supplementary/supplementary_source_inventory.csv) | The 21 sensitivity-study sources resolve relative to this directory. The four canonical sources resolve relative to [reference](..). |
| [Table inventory](supplementary/supplementary_table_inventory.csv) and [publication inventory](supplementary/publication_v1/publication_inventory.csv) | Original SHA-256 values for the 11 data tables and 10 publication files. |

ZIP member paths retain the original relative study paths. To inspect a single run, use its ID from the run plan. For example, `python -m zipfile -l reference/order23/evidence/runs/ad78f4f804a7451567a9.zip` lists the first partition's FedAvg seed-0 files. Extract into a separate working directory when reusing the files. Public dataset acquisition and waveform preprocessing are described in the [repository README](../../README.md#dataset-acquisition).
