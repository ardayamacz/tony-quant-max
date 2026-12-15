"""Repository runtime estimate, not account-wide billing; no paid services."""
import json,os,math
from urllib.request import Request,urlopen
from datetime import datetime,timezone
from pathlib import Path
def collect():
    now=datetime.now(timezone.utc);repo=os.environ.get("GITHUB_REPOSITORY");token=os.environ.get("GH_TOKEN")
    out={"month":now.strftime("%Y-%m"),"status":"UNAVAILABLE","note":"Completed-run wall-clock estimate only, excludes other repositories, retries, runner billing multipliers and actual account allowance. Not a guarantee of free use."}
    if not repo or not token:return out
    total=0;count=0;pages=0
    try:
        for page in range(1,11):
            req=Request(f"https://api.github.com/repos/{repo}/actions/runs?created=%3E%3D{now:%Y-%m}-01&status=completed&per_page=100&page={page}",headers={"Authorization":"Bearer "+token,"Accept":"application/vnd.github+json"})
            with urlopen(req,timeout=10) as r:data=json.load(r)
            runs=data.get("workflow_runs",[]);pages+=1
            for run in runs:
                if run.get("run_started_at") and run.get("updated_at"):
                    duration=(datetime.fromisoformat(run["updated_at"].replace("Z","+00:00"))-datetime.fromisoformat(run["run_started_at"].replace("Z","+00:00"))).total_seconds()
                    total+=math.ceil(max(0,duration)/60);count+=1
            if len(runs)<100:break
        out.update(status="ESTIMATE",estimated_rounded_wall_minutes=total,completed_runs=count,truncated=pages==10 and len(runs)==100)
    except Exception:out["status"]="UNAVAILABLE"
    return out
if __name__=="__main__":
    path=Path("output/xtony/usage.json");path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(collect(),indent=2))
