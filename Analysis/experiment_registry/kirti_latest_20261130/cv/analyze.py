"""Verify ten saved CV campaigns and compute exploratory matched contrasts.

Requires hydrated, SHA-verified Git LFS prediction objects via --artifact-root.
Only standard library; no model loading, training or inference. Earlier audits
and source artifacts are read-only. Shared S3 metric helpers retain their exact
source hash in the resulting provenance.
"""
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import statistics

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
LATEST="a846b4c5b0c6c111878afd35f88524e9a0a34a4a"
PREVIOUS="3c9c86275b1b8aa1f5e719ee2dc63f4f7d19beaa"
PRIOR=ROOT/"Analysis/experiment_registry/kirti_update_20261130"
HELPER=PRIOR/"metrics/analyze_s3.py"
spec=importlib.util.spec_from_file_location("saved_s3_metrics",HELPER)
metric=importlib.util.module_from_spec(spec)
spec.loader.exec_module(metric)
ARMS=("a149","b173","c152","s3","s24","d25","d50","d25-stepcoupled","d50-stepcoupled","e128")
HEADS=("whole_chain_mean","local_mean","local_attention")
SEEDS=(7,17,27)
RUN=Path("Analysis/three_heads_rerun/runs")


def require(ok,message):
    if not ok: raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(1<<20),b""): h.update(block)
    return h.hexdigest()


def verify_snapshot(path,record):
    raw=path.read_bytes()
    require(len(raw)==record["bytes"] and hashlib.sha256(raw).hexdigest()==record["sha256"]
        and hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()==record["git_blob_sha1"],
        "Pinned snapshot mismatch: "+path.name)


def load_arm(path,heads,common=None,enforce_counts=True):
    truth={} if common is None else common
    scores={(head,seed):{} for head in heads for seed in SEEDS}
    count=0
    with gzip.open(path,"rt",encoding="utf-8-sig",newline="") as stream:
        for raw in csv.DictReader(stream):
            key=(raw["head"],int(raw["seed"]))
            cid=raw["contrast_id"]
            require(key in scores and cid and cid not in scores[key],"Unexpected head/seed or duplicate prediction")
            row=dict(contrast_id=cid,domain=raw["domain"],family=raw["family"],fold=int(raw["fold"]),
                d=metric.finite(raw["d"]),frozen=metric.finite(raw["q_frozen"]),
                restores_wild_type=raw["restores_wild_type"]=="True")
            require(raw["restores_wild_type"] in ("True","False") and row["domain"] and row["family"]
                and row["fold"] in range(8) and row["d"]!=0,"Invalid prediction metadata or target")
            if common is not None: require(cid in truth,"Contrast outside common CV cohort")
            if cid in truth: require(truth[cid]==row,"Cross-arm/head/seed target, fold or frozen identity differs")
            else: truth[cid]=row
            scores[key][truth[cid]["contrast_id"]]=metric.finite(raw["q_learned"])
            count+=1
    require(all(set(values)==set(truth) for values in scores.values()),"Incomplete common contrast coverage")
    domains,families={},{}
    for row in truth.values():
        require(domains.setdefault(row["domain"],(row["family"],row["fold"]))==(row["family"],row["fold"]),"Domain spans families/folds")
        require(families.setdefault(row["family"],row["fold"])==row["fold"],"Family spans folds")
    if enforce_counts:
        require((len(truth),len(domains),len(families),set(families.values()))==(68273,208,84,set(range(8))),"CV cohort counts differ")
        require(count==68273*len(heads)*3,"Prediction row count differs")
    return truth,scores,dict(rows=count,contrasts=len(truth),domains=len(domains),families=len(families),
        heads=list(heads),seeds=list(SEEDS),folds=sorted(set(families.values())),zero_labels=0,
        cross_arm_labels_frozen_metadata_identical=True)


def contrasts_for(models):
    result=[]
    def add(group,left,right):
        require(left in models and right in models,"Contrast references unavailable model")
        result.append(dict(question=group,left=left,right=right))
    for arm in ARMS:
        for head in HEADS:
            name=arm+"/"+head
            if name in models: add("learned_vs_frozen",name,"frozen")
    for head in HEADS:
        for arm in ("b173","c152","s3"):
            add("output_feature_representation",arm+"/"+head,"a149/"+head)
        for left,right in (("b173","c152"),("b173","s3"),("c152","s3"),("b173","s24"),("s24","s3")):
            add("feature_ablation",left+"/"+head,right+"/"+head)
    for arm in ("a149","b173","c152","s3"):
        for head in HEADS[1:]: add("locality",arm+"/"+head,arm+"/whole_chain_mean")
    for head in HEADS[:2]:
        for arm in ("d25","d50"): add("training_fraction",arm+"/"+head,"b173/"+head)
        add("hidden_capacity","e128/"+head,"b173/"+head)
        for arm in ("d25","d50"): add("step_budget",arm+"/"+head,arm+"-stepcoupled/"+head)
    require(len({(r["left"],r["right"]) for r in result})==len(result),"Duplicate selected contrast")
    return result


def check_points(actual,reported,label):
    for key in ("family_macro_accuracy","flat_accuracy"):
        metric.close(actual[key],reported[key],label+":"+key)
    metric.close(actual["median_domain_spearman"],reported["per_domain_spearman"]["median"],label+":rho")
    require(actual["eligible_domains"]==reported["per_domain_spearman"]["domains"]
        and actual["excluded_domains"]==reported["per_domain_spearman"]["excluded"],"Spearman eligibility differs")


def derive(sources,artifact_root,progress=True):
    manifest=read(sources/"manifest.json")
    require(manifest["source_commit"]==LATEST,"Unexpected latest source revision")
    latest={r["source_path"]:r for r in manifest["files"]}
    old_manifest=read(PRIOR/"sources/manifest.json")
    old={r["path"]:r for r in old_manifest["files"]}
    common=None
    models,domains,families,validation={},{},{},{}
    metric_rows,domain_rows,family_rows,evidence=[],[],[],[]
    all_fit_records=0
    for arm in ARMS:
        payload_name=(RUN/arm/"predictions.csv.gz").as_posix()
        pointer=latest[payload_name]
        verify_snapshot(ROOT/pointer["snapshot_path"],pointer)
        payload=artifact_root/payload_name
        require(payload.stat().st_size==pointer["lfs_size"] and sha(payload)==pointer["lfs_oid"],"Missing or wrong hydrated LFS payload: "+arm)
        originals=[]
        for name in ("summary.json","run_record.json"):
            relative=(RUN/arm/name).as_posix()
            path=PRIOR/"sources"/relative
            verify_snapshot(path,old[relative])
            originals.append(read(path))
            evidence.append(dict(source_commit=PREVIOUS,**old[relative]))
        summary,record=originals
        require(summary["config"]==record["config"] and summary["runs"]==record["runs"],"Run summary/config mismatch")
        heads=summary["config"]["heads"].split(",")
        common,scores,counts=load_arm(payload,heads,common)
        validation[arm]=counts
        evidence.append(dict(source_commit=LATEST,path=payload_name,pointer_sha256=pointer["sha256"],
            hydrated_sha256=pointer["lfs_oid"],hydrated_bytes=pointer["lfs_size"]))
        for row in common.values():
            require(row["family"] in record["fold_assignment"][str(row["fold"])]["test"],"Observed test fold differs from run record")
        fits={(r["head"],r["seed"],r["fold"]):r for r in record["runs"]}
        require(len(fits)==len(record["runs"])==len(heads)*3*8,"Fit-record coverage differs")
        all_fit_records+=len(fits)
        for head in heads:
            name=arm+"/"+head
            ensemble={cid:statistics.fmean(scores[head,seed][cid] for seed in SEEDS) for cid in common}
            point,dom,fam=metric.metrics(common,ensemble)
            check_points(point,summary["heads"][head],name)
            per_seed=[]
            for seed in SEEDS:
                seed_point,seed_dom,seed_fam=metric.metrics(common,scores[head,seed])
                per_seed.append(dict(seed=seed,**seed_point))
                metric_rows.append(dict(model=name,aggregation="individual_seed",seed=seed,**seed_point))
                for fold in range(8):
                    fold_families={row["family"] for row in common.values() if row["fold"]==fold}
                    measured=statistics.fmean(seed_fam[f]["accuracy"] for f in fold_families)
                    fit=fits[head,seed,fold]
                    metric.close(measured,fit["test_family_macro_accuracy"],name+":fit_accuracy")
                    require(fit["test"]==sum(row["count"] for row in seed_dom.values() if row["fold"]==fold),"Fit test count differs")
            models[name]=dict(ensemble=point,per_seed=per_seed,
                mean_per_seed={key:dict(mean=statistics.mean(r[key] for r in per_seed),sd=statistics.stdev(r[key] for r in per_seed))
                    for key in ("family_macro_accuracy","median_domain_spearman")})
            domains[name],families[name]=dom,fam
            metric_rows.append(dict(model=name,aggregation="ensemble_mean_score",seed="",**point))
            domain_rows.extend(dict(model=name,**row) for row in dom.values())
            family_rows.extend(dict(model=name,**row) for row in fam.values())
        frozen_values={cid:row["frozen"] for cid,row in common.items()}
        frozen_point,frozen_dom,frozen_fam=metric.metrics(common,frozen_values)
        check_points(frozen_point,summary["frozen"],arm+":frozen")
        if progress: print(json.dumps(dict(stage="arm_verified",arm=arm,rows=counts["rows"],all_fit_test_metrics_matched=True)),flush=True)
    require(all_fit_records==600,"Expected600 published fit records")
    models["frozen"]=dict(ensemble=frozen_point)
    domains["frozen"],families["frozen"]=frozen_dom,frozen_fam
    metric_rows.append(dict(model="frozen",aggregation="fixed_reference",seed="",**frozen_point))
    domain_rows.extend(dict(model="frozen",**row) for row in frozen_dom.values())
    family_rows.extend(dict(model="frozen",**row) for row in frozen_fam.values())
    component_path=PRIOR/"folds/known_family_components.json"
    components=read(component_path)
    require(components["families"]==84 and components["blocks"]==83,"Known component mapping differs")
    groupings={"family_bootstrap":{f:f for f in frozen_fam},"known_component_sensitivity":components["family_to_block"]}
    contrasts=contrasts_for(models)
    for i,row in enumerate(contrasts):
        left,right=row["left"],row["right"]
        for grouping,mapping in groupings.items():
            row[grouping]=metric.paired(domains[left],families[left],domains[right],families[right],mapping)
        if progress and (i<3 or (i+1)%10==0):
            print(json.dumps(dict(stage="contrasts",completed=i+1,total=len(contrasts),left=left,right=right,
                family_accuracy=row["family_bootstrap"]["accuracy"],family_spearman=row["family_bootstrap"]["spearman"])),flush=True)
    report=dict(status="all_ten_cv_prediction_tables_verified",source_commit=LATEST,summary_source_commit=PREVIOUS,
        validation=validation,fit_records_with_reproduced_test_accuracy=all_fit_records,
        common_cross_arm_contrasts=68273,common_domains=208,common_families=84,models=models,contrasts=contrasts,
        selected_comparisons=len(contrasts),protocol=read(HERE/"protocol.json"),
        provenance=dict(inputs=evidence,metric_helper=dict(path=HELPER.relative_to(ROOT).as_posix(),sha256=sha(HELPER)),
            known_components=dict(path=component_path.relative_to(ROOT).as_posix(),sha256=sha(component_path)),script_sha256=sha(Path(__file__))),
        gaps_closed=["All ten raw prediction tables verified against pinned LFS payload hashes and shared contrast/target/frozen/fold metadata",
            "All600 fit-record outer-test accuracies independently reproduced; all published aggregate points reproduced",
            "Feature, locality, data-fraction and capacity comparisons now have directly paired saved-score evidence"],
        limitations=["Pointwise exploratory intervals for67 selected contrasts and two endpoints; no multiplicity adjustment or global-significance claim.",
            "Intervals are conditional on saved fitted seed ensembles and their CV assignments, not training-resampling uncertainty.",
            "New cohort/ CSVs describe the corrected113737-pair mixed cohort and do not match the historical CV input hashes; CV prepared input/tensor/checkpoint lineage remains incomplete.",
            "Known83-component sensitivity only incorporates recorded links;64 domains lack inherited source metadata and unknown endpoint/homology links remain possible.",
            "C152-minus-S3 and B173-minus-S24 jointly remove decoder128 and identity21; they do not isolate decoder state alone.",
            "No prediction inference, model fitting, or new experimental measurements are performed; source values remain unchanged."],
        new_training=False,new_inference=False)
    return report,metric_rows,domain_rows,family_rows


def output_bytes(report,metric_rows,domain_rows,family_rows):
    output={"summary.json":(json.dumps(report,indent=2,allow_nan=False)+"\n").encode()}
    contrast_rows=[]
    for row in report["contrasts"]:
        for grouping in ("family_bootstrap","known_component_sensitivity"):
            for key in ("accuracy","spearman"):
                entry=row[grouping][key];lo,hi=entry["interval_95"]
                contrast_rows.append(dict(question=row["question"],left=row["left"],right=row["right"],grouping=grouping,
                    metric=entry["metric"],point=entry["point"],lower_95=lo,upper_95=hi,
                    interval_excludes_zero=lo>0 or hi<0,direction="positive" if lo>0 else "negative" if hi<0 else "includes_zero",
                    resampling_groups=row[grouping]["resampling_groups"]))
    for name,rows in (("metrics.csv",metric_rows),("per_domain.csv",domain_rows),("per_family.csv",family_rows),("contrasts.csv",contrast_rows)):
        stream=io.StringIO(newline="");writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader();writer.writerows(rows);output[name]=stream.getvalue().encode()
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources",type=Path,default=HERE.parent/"sources")
    parser.add_argument("--artifact-root",type=Path,default=ROOT/"Runs/kirti-latest-artifacts")
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    result=derive(args.sources,args.artifact_root)
    for name,raw in output_bytes(*result).items():
        path=HERE/name
        if args.write:path.write_bytes(raw)
        else:require(path.read_bytes()==raw,"Published CV output differs: "+name)
    print(json.dumps(dict(verified=not args.write,arms=10,fit_records=600,contrasts=result[0]["selected_comparisons"],new_training=False)))


if __name__=="__main__":main()
