"""Typeset Supplementary Tables S2–S6 from their frozen CSVs without running any models."""
import argparse
from pathlib import Path

from verify_order23 import PANELS, PUBLICATION, TABLES, printed_row, read_csv


PREAMBLE = r"""
\documentclass[10pt,a4paper]{article}
\usepackage[landscape,margin=18mm]{geometry}
\usepackage{booktabs}
\usepackage{longtable}
\usepackage{array}
\usepackage{amsmath}
\usepackage[T1]{fontenc}

\setlength{\tabcolsep}{4pt}
\renewcommand{\arraystretch}{1.15}
\setlength{\LTpre}{4pt}
\setlength{\LTpost}{4pt}
\setlength{\parindent}{0pt}
\pagestyle{plain}

\begin{document}

{\small\itshape Supplementary material for:
A Comparative Study of Federated Learning Methods
for ECG Classification Under Cross-Dataset Heterogeneity}
\par\medskip

\small
"""

SECTIONS = {
    "S2": (
        'Supplementary Table S2. INCART patient partitions',
        (
            'Patient assignments and class distributions for the five supplementary patient-disjoint '
            'configurations on D2. Partition numbers 1--5 correspond to the internal policies '
            'patient_group5_0 through patient_group5_4. PTB-XL partitions remain unchanged. Positive '
            'prevalence is expressed as a percentage. P/N denotes the positive-to-negative window '
            'ratio.'
        ),
        ['Partition', 'Split', 'Patient IDs', 'Patients', 'Records', 'Windows',
         'Positive', 'Negative', 'Positive (%)', 'P/N'],
        'llp{7cm}rrrrrrr',
    ),
    "S3": (
        'Supplementary Table S3. Partition-level optimizer performance',
        (
            'Mean and sample standard deviation across three matched random seeds (0--2) within each '
            'partition configuration. PR-AUC is calculated as average precision. Fixed MCC uses a '
            'threshold of 0.5; tuned MCC uses domain-specific validation-selected thresholds. Lower '
            'Brier scores indicate better probabilistic prediction accuracy.'
        ),
        ['Domain', 'Partition', 'Method', 'ROC-AUC', 'PR-AUC', 'Fixed MCC',
         'Tuned MCC', 'Brier score'],
        'lllccccc',
    ),
    "S4": (
        'Supplementary Table S4. Comparison of original and multi-partition results',
        (
            'The original comparison uses ten seeds (0--9), whereas the matched reference uses seeds '
            '0--2 from the same fixed partition. The five-partition results are summarized across '
            'partition-level means calculated from three seeds per configuration. Standard deviations '
            'for the original and matched references describe training-seed variability; standard '
            'deviations for the five-partition analysis describe between-partition variability. The '
            'final column reports the five-partition mean minus the matched three-seed reference. These '
            'contrasts are descriptive.'
        ),
        ['Domain', 'Metric', 'Method', 'Original (10 seeds)', 'Matched (3 seeds)',
         'Five partitions', 'Partition range', 'Matched difference'],
        'lllccccc',
    ),
    "S5A": (
        'Supplementary Table S5A. Paired optimizer differences',
        (
            'Optimizer differences were matched by partition and seed, averaged over three seeds within '
            'each partition, and summarized over five partitions. Positive differences favor method A; '
            'Brier score differences are oriented so that lower scores are favorable. Wins and ties are '
            'based on partition-level mean differences. Reported standard deviations and ranges are '
            'descriptive rather than independent-cohort confidence intervals.'
        ),
        ['Domain', 'Metric', 'Method A', 'Method B', 'Mean difference',
         'Observed range', 'A wins', 'B wins', 'Ties'],
        'llllccrrr',
    ),
    "S5B": (
        'Supplementary Table S5B. Optimizer ranking consistency',
        (
            'Ranks are calculated from the optimizer means within each of the five partition '
            'configurations. Rank 1 denotes the best observed performance under the corresponding '
            'metric. Lower Brier scores are favorable. Ranking counts describe the evaluated '
            'configurations and do not establish statistically significant superiority.'
        ),
        ['Domain', 'Metric', 'Method', 'Mean rank', 'Best rank', 'Worst rank',
         'First place', 'Top two', 'Partitions'],
        'lllrrrrrr',
    ),
    "S5C": (
        'Supplementary Table S5C. Partition influence on paired comparisons',
        (
            'The full mean difference is calculated across all five partitions. The remaining-mean '
            'range is obtained by omitting one partition at a time from the descriptive aggregation. No '
            'models were retrained or reselected. Sign reversals describe changes in the direction of '
            'the aggregated difference. All five partitions remain included in the reported main '
            'results.'
        ),
        ['Domain', 'Metric', 'Method A', 'Method B', 'Full difference',
         'Remaining-mean range', 'Sign reversals'],
        'llllccr',
    ),
    "S6A": (
        'Supplementary Table S6A. Validation-selected threshold transfer',
        (
            'MCC differences are calculated as validation-tuned MCC minus fixed-threshold MCC on '
            'held-out test data. Values are averaged across three matched seeds within each partition '
            'and then summarized across five partitions. Positive differences indicate improved '
            'held-out MCC. Improved-run counts refer to the 15 training runs per optimizer and domain.'
        ),
        ['Domain', 'Method', 'MCC difference', 'Partition range',
         'Improved partitions', 'Improved runs'],
        'llcccc',
    ),
    "S6B": (
        'Supplementary Table S6B. Probability saturation diagnostics',
        (
            'Percentages of saved test predictions at exactly zero or one and within 0.000001 of either '
            'endpoint. Near-zero and near-one percentages include exact endpoint predictions. Fractions '
            'are first averaged across three seeds per partition and then summarized as mean and sample '
            'standard deviation across five partitions. These diagnostics characterize probability '
            'saturation, not calibration error directly.'
        ),
        ['Domain', 'Method', 'Exact zero (%)', 'Exact one (%)', 'Near zero (%)',
         'Near one (%)'],
        'llcccc',
    ),
}


def escape(text):
    mapping = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
               "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(mapping.get(char, char) for char in text)


def publication_order(panel, row):
    methods = ["fedavg", "fedavgm", "fedprox", "fedadam"]
    metrics = ["roc_auc", "average_precision", "mcc", "f1", "brier"]
    if panel == "S2":
        return int(row["partition"]), ["train", "val", "test"].index(row["split"])
    key = [["PTB", "INCART"].index(row["domain"])]
    if panel == "S3":
        key.append(int(row["partition"]))
    if "metric" in row:
        key.extend([metrics.index(row["metric"]), ["fixed", "validation_tuned"].index(row["threshold_mode"])])
    return key + [methods.index(row[field]) for field in ("method", "method_a", "method_b") if field in row]


def section(panel):
    title, description, headers, alignment = SECTIONS[panel]
    rows = sorted(read_csv(TABLES / f"Supplementary_Table_{panel}.csv"),
                  key=lambda row: publication_order(panel, row))
    header = " & ".join(map(escape, headers)) + r" \\"
    body = [" & ".join(printed_row(panel, row)) + r" \\" for row in rows]
    return "\n".join([
        r"\section*{" + escape(title) + "}", escape(description) + r"\par", r"\medskip",
        r"\begin{longtable}{@{}" + alignment + "@{}}",
        r"\toprule", header, r"\midrule", r"\endfirsthead", r"\toprule", header, r"\midrule", r"\endhead",
        r"\midrule", r"\multicolumn{" + str(len(headers)) + r"}{r}{\footnotesize Continued on next page} \\",
        r"\endfoot", r"\bottomrule", r"\endlastfoot", *body, r"\end{longtable}"
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="write the five verified LaTeX files to a new directory")
    args = parser.parse_args()
    documents = {}
    for doc, panels in PANELS.items():
        name = f"Supplementary_Table_{doc}.tex"
        sections = "\n\\clearpage\n".join(section(panel) for panel in panels)
        data = (PREAMBLE + "\n" + sections + "\n\\end{document}\n").encode()
        if data != (PUBLICATION / name).read_bytes():
            raise ValueError(f"Rebuilt LaTeX differs from {name}")
        documents[name] = data
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=False)
        for name, data in documents.items():
            (args.output_dir / name).write_bytes(data)
    print("All five LaTeX documents reproduce the archived bytes from the supplementary CSVs.")


if __name__ == "__main__":
    main()
