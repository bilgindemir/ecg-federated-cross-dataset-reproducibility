"""Verify the archived five-partition D2 study using only the Python standard library."""
import argparse
from collections import Counter
import csv
import hashlib
import io
from itertools import product
import json
from pathlib import Path
import re
from zipfile import ZipFile


REFERENCE = Path(__file__).resolve().parents[1] / "reference"
STUDY = REFERENCE / "order23"
TABLES = STUDY / "supplementary"
PUBLICATION = TABLES / "publication_v1"
PANELS = {"S2": ["S2"], "S3": ["S3"], "S4": ["S4"],
          "S5": ["S5A", "S5B", "S5C"], "S6": ["S6A", "S6B"]}
METHODS = {"fedavg": "FedAvg", "fedavgm": "FedAvgM", "fedprox": "FedProx", "fedadam": "FedAdam"}
SPLITS = ("train", "val", "test")
DETAILS = {"S5C_partition_details": 300, "S6B_seed_details": 120, "S6B_partition_details": 40}
PANEL_ROWS = {"S2": 15, "S3": 40, "S4": 48, "S5A": 60, "S5B": 40, "S5C": 60, "S6A": 8, "S6B": 8}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_bytes())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def number(value, digits=4, signed=False):
    x = float(value)
    if round(x, digits) == 0:
        x = 0.0
    return format(x, f"{'+' if signed else ''}.{digits}f")


def mean_sd(mean, sd, signed=False, scale=1):
    return "$" + number(float(mean) * scale, signed=signed) + r"\pm" + number(float(sd) * scale) + "$"


def interval(low, high, signed=False):
    return f"$[{number(low, signed=signed)}, {number(high, signed=signed)}]$"


def printed_row(panel, r):
    """Format the columns actually printed in this panel, including rounding and units."""
    if panel == "S2":
        fields = ["partition", "split", "patient_ids", "patients", "records", "windows", "positives", "negatives"]
        return [r[key] for key in fields] + [
            number(100 * float(r["positive_prevalence"]), 2), number(r["positive_negative_ratio"])
        ]
    domain = {"PTB": "PTB-XL", "INCART": "INCART"}[r["domain"]]
    if panel == "S3":
        metrics = ["roc_auc", "pr_auc", "fixed_mcc", "tuned_mcc", "brier"]
        return [domain, r["partition"], METHODS[r["method"]]] + [
            mean_sd(r[key + "_mean"], r[key + "_std"]) for key in metrics
        ]
    if panel == "S6A":
        return [domain, METHODS[r["method"]], mean_sd(r["mean_delta_mcc"], r["partition_std_delta"], signed=True),
                interval(r["worst_partition_delta"], r["best_partition_delta"], signed=True),
                r["improved_partitions"] + "/5", r["improved_runs"] + "/15"]
    if panel == "S6B":
        return [domain, METHODS[r["method"]]] + [
            mean_sd(r[key + "_mean"], r[key + "_std"], scale=100)
            for key in ("exact_zero", "exact_one", "near_zero", "near_one")
        ]
    metric = {"roc_auc": "ROC-AUC", "average_precision": "PR-AUC", "mcc": "MCC",
              "f1": "F1-score", "brier": "Brier score"}[r["metric"]]
    if r["metric"] in {"mcc", "f1"}:
        metric += {"fixed": " (fixed)", "validation_tuned": " (tuned)"}[r["threshold_mode"]]
    if panel == "S4":
        return [domain, metric, METHODS[r["method"]],
                mean_sd(r["canonical_10seed_mean"], r["canonical_10seed_std"]),
                mean_sd(r["canonical_3seed_mean"], r["canonical_3seed_std"]),
                mean_sd(r["order23_mean"], r["order23_partition_std"]),
                interval(r["order23_partition_min"], r["order23_partition_max"]),
                number(r["delta_vs_canonical_3seed"], signed=True)]
    if panel == "S5B":
        return [domain, metric, METHODS[r["method"]], number(r["mean_rank"], 2),
                number(r["best_rank"], 2), number(r["worst_rank"], 2),
                r["first_place_count"], r["top_two_count"], r["partitions"]]
    pair = [domain, metric, METHODS[r["method_a"]], METHODS[r["method_b"]]]
    if panel == "S5A":
        return pair + [mean_sd(r["mean_delta"], r["partition_std"], signed=True),
                       interval(r["minimum_delta"], r["maximum_delta"], signed=True),
                       r["a_wins"], r["b_wins"], r["ties"]]
    if panel == "S5C":
        return pair + [number(r["full_mean_delta"], signed=True),
                       interval(r["minimum_remaining_delta"], r["maximum_remaining_delta"], signed=True),
                       r["sign_reversals"]]
    raise ValueError(f"Unknown publication panel {panel}")


def verify_tables():
    sources = read_csv(TABLES / "supplementary_source_inventory.csv")
    roots = {"order23": STUDY, "canonical": REFERENCE}
    require(len(sources) == 25 == len({(r["source_workspace"], r["relative_path"]) for r in sources}),
            "Source inventory coverage")
    for r in sources:
        path = roots[r["source_workspace"]] / r["relative_path"]
        require(digest(path.read_bytes()) == r["sha256"], f"Source hash mismatch at {path}")

    expected = {f"Supplementary_Table_{k}.csv": v for k, v in (PANEL_ROWS | DETAILS).items()}
    inventory = read_csv(TABLES / "supplementary_table_inventory.csv")
    require(len(inventory) == len(expected) and {r["artifact"] for r in inventory} == set(expected),
            "Table inventory coverage")
    data = {}
    for r in inventory:
        name = r["artifact"]
        path = TABLES / name
        rows = read_csv(path)
        require(len(rows) == int(r["rows"]) == expected[name], f"Row count for {name}")
        require(digest(path.read_bytes()) == r["sha256"], f"Table hash for {name}")
        data[name] = rows

    files = read_csv(PUBLICATION / "publication_inventory.csv")
    names = {f"Supplementary_Table_{doc}.{ext}" for doc in PANELS for ext in ("tex", "pdf")}
    require(len(files) == len(names) and {r["artifact"] for r in files} == names, "Publication inventory coverage")
    for r in files:
        content = (PUBLICATION / r["artifact"]).read_bytes()
        require(len(content) == int(r["bytes"]) and digest(content) == r["sha256"], r["artifact"])
    for document, panels in PANELS.items():
        source = (PUBLICATION / f"Supplementary_Table_{document}.tex").read_text(encoding="utf-8")
        bodies = re.findall(r"\\endlastfoot\s*(.*?)\\end\{longtable\}", source, re.DOTALL)
        require(len(bodies) == len(panels), document)
        for panel, body in zip(panels, bodies):
            actual = Counter(line.strip() for line in body.splitlines() if line.strip())
            rows = data[f"Supplementary_Table_{panel}.csv"]
            target = Counter(" & ".join(printed_row(panel, r)) + r" \\" for r in rows)
            require(actual == target, f"Printed cells disagree with {panel} CSV")
    print("Verified 25 source hashes, 11 CSVs (739 rows), 10 publication files and 279 printed rows in 8 panels.")
    return data["Supplementary_Table_S2.csv"]


def verify_protocol(s2):
    plan = read_json(STUDY / "run_plan.json")
    frozen = read_json(STUDY / "stage1_pass.json")
    policies = [f"patient_group5_{i}" for i in range(5)]
    require({(j["policy"], j["config"]["method"], j["config"]["seed"]) for j in plan} ==
            set(product(policies, METHODS, range(3))), "Run plan coverage")
    jobs = {j["run_id"]: j for j in plan}
    require(len(plan) == len(jobs) == 60, "Duplicate or missing jobs")
    progress = read_csv(STUDY / "training_progress_final.csv")
    require(len(progress) == 60 and {r["run_id"] for r in progress} == set(jobs), "Run coverage")
    for r in progress:
        j = jobs[r["run_id"]]
        require((r["status"], int(r["completed_rounds"]), r["policy"], r["method"], int(r["seed"])) ==
                ("COMPLETE", 20, j["policy"], j["config"]["method"], j["config"]["seed"]), r["run_id"])
    code = {p.name: digest(p.read_bytes()) for p in (STUDY / "code/ecg_revision_order23").glob("*.py")}
    code_hash = digest(json.dumps(code, sort_keys=True, separators=(",", ":")).encode())
    require(code_hash == frozen["fork_code_hash"], "Training source fingerprint")
    groups = [set(g) for g in read_json(STUDY / "patient_groups.json")["groups"]]
    universe = set(range(1, 33))
    require(sum(map(len, groups)) == len(universe) and set.union(*groups) == universe, "Patient groups")
    for i, policy in enumerate(policies):
        test, val = groups[i], groups[(i + 1) % 5]
        roles = {"train": universe - test - val, "val": val, "test": test}
        rows = [r for r in s2 if r["policy"] == policy]
        require(len(rows) == 3 and {r["split"] for r in rows} == set(SPLITS), policy)
        for r in rows:
            patients = {int(p.removeprefix("P")) for p in r["patient_ids"].split(", ")}
            require(patients == roles[r["split"]] and len(patients) == int(r["patients"]), policy)
            require(r["data_id"] == frozen["data_ids"][i], policy)
    thresholds = read_csv(STUDY / "stage3/validation_thresholds.csv")
    tests = read_csv(STUDY / "stage3/d2_test_results.csv")
    domains = ("PTB", "INCART")
    val = {(r["run_id"], r["domain"]): r for r in thresholds}
    require(len(thresholds) == len(val) == 120 and set(val) == set(product(jobs, domains)), "Validation coverage")
    require(len(tests) == 240 and {(r["run_id"], r["domain"], r["threshold_mode"]) for r in tests} ==
            set(product(jobs, domains, ("fixed", "validation_tuned"))), "Test coverage")
    for r in tests:
        v = val[r["run_id"], r["domain"]]
        require(v["scope"] == "val" and r["scope"] == "test", "Validation/test split")
        require(v["code_hash"] == code_hash and v["checkpoint_sha256"] == r["checkpoint_sha256"], r["run_id"])
        threshold = 0.5 if r["threshold_mode"] == "fixed" else float(v["threshold"])
        require(float(r["threshold"]) == threshold, f"Decision threshold for {r['run_id']}")
    print("Verified 5 patient-disjoint INCART partitions, 60 completed runs, 1,200 rounds and 120 validation thresholds.")
    return jobs, val


def verify_evidence(jobs, val):
    inventory = read_csv(STUDY / "evidence_inventory.csv")
    archives = {}
    for r in inventory:
        archives.setdefault(r["archive"], {})[r["member"]] = r
    partitions = {j["data_id"] for j in jobs.values()}
    expected = {f"evidence/runs/{rid}.zip" for rid in jobs} | {
        f"evidence/manifests/{partition}.zip" for partition in partitions
    }
    require(len(inventory) == 565 and set(archives) == expected, "Evidence inventory coverage")
    for path, entries in archives.items():
        with ZipFile(STUDY / path) as z:
            require(len(z.namelist()) == len(entries) and set(z.namelist()) == set(entries), path)
            for name, r in entries.items():
                content = z.read(name)
                require(len(content) == int(r["bytes"]) and digest(content) == r["sha256"], name)

            key = Path(path).stem
            if key in partitions:
                prefix = f"manifests/{key}/"
                require(set(entries) == {prefix + f for f in (
                    "provenance.json", "records.csv", "train_index.csv", "val_index.csv", "test_index.csv"
                )}, path)
                manifest = json.loads(z.read(prefix + "provenance.json"))
                require(manifest["data_id"] == key, path)
                rows = csv.DictReader(io.StringIO(z.read(prefix + "records.csv").decode()))
                incart = [r for r in rows if r["domain"] == "INCART"]
                require(len(incart) == 75, path)
                for split in SPLITS:
                    ids = {r["patient"] for r in incart if r["split"] == split}
                    require(ids == set(manifest["patients"][split]), path)
                continue

            job = jobs[key]
            prefix = f"study/runs/{key}/"
            result_name = f"stage3/test_results/{key}.json"
            prediction_name = f"stage3/test_predictions/{key}.csv"
            thresholds = {d: f"stage3/validation_thresholds/{key}_{d}.json" for d in ("PTB", "INCART")}
            members = {prefix + f for f in ("config.json", "history.json", "complete.json", "best.pt", "last.pt")}
            require(set(entries) == members | set(thresholds.values()) | {result_name, prediction_name}, path)
            config = json.loads(z.read(prefix + "config.json"))
            completion = json.loads(z.read(prefix + "complete.json"))
            history = json.loads(z.read(prefix + "history.json"))
            require(config["run_id"] == completion["run_id"] == key and config["data_id"] == job["data_id"], key)
            require(completion["config"] == job["config"] and completion["total_rounds"] == 20, key)
            require([r["round"] for r in history] == list(range(1, 21)), key)
            best = max(history, key=lambda r: r["selection_score"])
            require(best["round"] == completion["best_round"] and best["selection_score"] == completion["best_score"], key)
            result = json.loads(z.read(result_name))
            identity = result["identity"]
            require(identity["run_id"] == key and identity["data_id"] == job["data_id"], key)
            require(entries[prediction_name]["sha256"] == result["prediction_sha256"], prediction_name)
            require(len(result["rows"]) == 4, result_name)
            for domain, name in thresholds.items():
                threshold = json.loads(z.read(name))
                require(entries[name]["sha256"] == identity["threshold_hashes"][domain], name)
                require(entries[prefix + "best.pt"]["sha256"] == identity["checkpoint_sha256"] ==
                        val[key, domain]["checkpoint_sha256"] == threshold["checkpoint_sha256"], key)
                require(threshold["best_round"] == best["round"] and
                        threshold["threshold"] == float(val[key, domain]["threshold"]), name)
    print("Verified 565 original files in 60 run archives and 5 partition archives, including historical prediction, "
          "threshold and selected-checkpoint hashes.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", action="store_true", help="also read and verify all 65 ZIP archives")
    args = parser.parse_args()
    s2 = verify_tables()
    jobs, val = verify_protocol(s2)
    if args.evidence:
        verify_evidence(jobs, val)


if __name__ == "__main__":
    main()
