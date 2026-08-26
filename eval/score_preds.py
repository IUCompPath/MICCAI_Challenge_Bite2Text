import json, os, time, sys, statistics as st
from radfact_lite import ModelConfig, PipelineModels, RadFactLitePipeline, ReportType

preds = json.load(open(sys.argv[1]))
M = "/N/slate/skachole/b2t/meta"
idx = {o["case"]: o for o in (json.loads(l) for l in
       open(f"{M}/dataset_index.jsonl", encoding="utf-8"))}
cases = [c for c in preds if idx.get(c, {}).get("target")]
print(f"scoring {len(cases)} cases", flush=True)

import os
if os.getenv("RADFACT_BACKEND","local")=="openai":
    cfg = ModelConfig(
        model=os.getenv("RADFACT_MODEL","gpt-4.1-mini"),
        provider="openai",
        base_url="https://api.openai.com/v1",
        timeout=float(os.getenv("RADFACT_TIMEOUT","60")),
        max_retries=int(os.getenv("RADFACT_MAX_RETRIES","2")),
    )
else:
    cfg = ModelConfig(model="judge", provider="ollama",
                      base_url="http://127.0.0.1:8000/v1", timeout=120.0, max_retries=2)
pipe = RadFactLitePipeline(
    models=PipelineModels(parse_model=cfg, entailment_model=cfg, filtering_model=cfg),
    report_type=ReportType.TOOTHFAIRY)

t0 = time.time()
agg, per = pipe.compute_radfact(
    candidates_by_id={c: preds[c] for c in cases},
    references_by_id={c: idx[c]["target"] for c in cases},
    is_narrative_text=True, filter_negatives=False)
print(f"\nelapsed {time.time()-t0:.0f}s  failures={agg.num_llm_failures}")
print(f"logical_precision = {agg.logical_precision:.4f}")
print(f"logical_recall    = {agg.logical_recall:.4f}")
print(f"logical_f1        = {agg.logical_f1:.4f}")
cc = [r.candidate_count for r in per]
print(f"candidate phrases: median={st.median(cc):.0f} max={max(cc)}  "
      f"(>40 = repetition blowup: {sum(x>40 for x in cc)} cases)")
worst = sorted(per, key=lambda r: r.logical_f1)[:3]
for r in worst:
    print(f"  worst {r.sample_id}: F1={r.logical_f1:.2f} cand={r.candidate_count}")
