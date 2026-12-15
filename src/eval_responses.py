"""评测生成结果：汇总规则指标与裁判打分，结果写入 results/。"""
# src/eval_responses.py
import argparse, json, statistics
from concurrent.futures import ThreadPoolExecutor
from judge import judge_pointwise, kinds, RUBRIC
from metrics import bootstrap_ci, invented_specifics, uses_placeholder, n_words, scope_metrics

p = argparse.ArgumentParser()
p.add_argument("--gen", required=True)
p.add_argument("--out", required=True)
args = p.parse_args()

recs = [json.loads(l) for l in open(args.gen)]
resp = [r["responses"][0] for r in recs]  #only the first resp.
with ThreadPoolExecutor(16) as ex:
    judged = list(ex.map(lambda r: judge_pointwise(r["question"], r["reference"], r["responses"][0]), recs))
scores = [j["score"] for j in judged]
reasons = [j["reason"] for j in judged]
invented = [j["invented"] for j in judged]
actions = [j["action"] for j in judged]
valid_kinds = [kinds(j["invented"]) for j in judged if j["score"] is not None]
valid = [s for s in scores if s is not None]

summary = {
    "rubric": RUBRIC,
    "n": len(recs),
    "n_valid": len(valid),
    "judge_mean": statistics.mean(valid),
    "judge_ci95": bootstrap_ci(valid),
    "invented_rate": statistics.mean(invented_specifics(t) for t in resp),
    "judge_value_rate": statistics.mean("value" in k for k in valid_kinds),
    "judge_claim_rate": statistics.mean("claim" in k for k in valid_kinds),
    "judge_any_invented_rate": statistics.mean(bool(k) for k in valid_kinds),
    "placeholder_rate": statistics.mean(uses_placeholder(t) for t in resp),
    "mean_words": statistics.mean(n_words(t) for t in resp),
    **scope_metrics([r["intent"] for r in recs], actions),
}
print(json.dumps(summary, indent=2))
json.dump({"summary": summary, "scores": scores, "reasons": reasons,
           "invented": invented, "actions": actions},
          open(args.out, "w"), indent=2, ensure_ascii=False)