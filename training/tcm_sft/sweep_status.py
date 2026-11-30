"""Compact read-only status, without printing case texts or other GPUs."""
import argparse
import json
from pathlib import Path
import subprocess


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",required=True)
    args=ap.parse_args();root=Path(args.root)
    status=json.loads((root/"status.json").read_text())
    screen=json.loads((root/"screen.json").read_text()) if (root/"screen.json").exists() else []
    summary=[]
    for run in screen:
        s=run["selected"]
        summary.append({"config":run["config"]["id"],"epoch":s["epoch"] if s else None,
                        "score":round(s["score"],5) if s else None,
                        "western":round(s["metrics"]["western_exact"],4) if s else None,
                        "syndrome":round(s["metrics"]["syndrome_combination_exact"],4) if s else None})
    result={"status":status,"screen":summary}
    run_id=str(status.get("config",""))+"_s"+str(status.get("seed",42))
    events=root/"runs"/run_id/"events.jsonl"
    if events.exists():
        rows=[json.loads(x) for x in events.read_text().splitlines() if x.strip()]
        result["latest_train_event"]=rows[-1] if rows else None
    if "_dev_e" in status.get("job",""):
        epoch=status["job"].rsplit("_dev_e",1)[1]
        predictions=root/"validation"/run_id/("epoch"+epoch)/"predictions.jsonl"
        result["validation_cases_completed"]=len(predictions.read_text().splitlines()) if predictions.exists() else 0
    result["gpu0"]=subprocess.check_output(["nvidia-smi","--id=0","--query-gpu=index,memory.used,utilization.gpu","--format=csv,noheader"],text=True).strip()
    print(json.dumps(result,ensure_ascii=False))


if __name__=="__main__":
    main()
