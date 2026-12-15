"""Repository runtime estimate, not account-wide billing; no paid services."""

import json, os, math
from urllib.request import Request, urlopen
from datetime import datetime, timezone
from pathlib import Path


def collect():
    now = datetime.now(timezone.utc)
    repo = os.environ.get("GITHUB_REPOSITORY")
    token = os.environ.get("GH_TOKEN")
    out = {
        "month": now.strftime("%Y-%m"),
        "status": "UNAVAILABLE",
        "note": "Completed-run wall-clock estimate only, excludes other repositories, retries, runner billing multipliers and actual account allowance. Not a guarantee of free use.",
    }
    if not repo or not token:
        return out
    total = 0
    count = 0
    pages = 0
    daily = {}
    failures = 0
    try:
        for page in range(1, 11):
            req = Request(
                f"https://api.github.com/repos/{repo}/actions/runs?created=%3E%3D{now:%Y-%m}-01&status=completed&per_page=100&page={page}",
                headers={
                    "Authorization": "Bearer " + token,
                    "Accept": "application/vnd.github+json",
                },
            )
            with urlopen(req, timeout=10) as r:
                data = json.load(r)
            runs = data.get("workflow_runs", [])
            pages += 1
            for run in runs:
                if run.get("run_started_at") and run.get("updated_at"):
                    duration = (
                        datetime.fromisoformat(run["updated_at"].replace("Z", "+00:00"))
                        - datetime.fromisoformat(
                            run["run_started_at"].replace("Z", "+00:00")
                        )
                    ).total_seconds()
                    minutes = math.ceil(max(0, duration) / 60)
                    total += minutes
                    count += 1
                    key = run["run_started_at"][:10]
                    daily[key] = daily.get(key, 0) + minutes
                    failures += run.get("conclusion") == "failure"
            if len(runs) < 100:
                break
        out.update(
            status="ESTIMATE",
            estimated_rounded_wall_minutes=total,
            completed_runs=count,
            daily_utc=daily,
            failed_runs=failures,
            truncated=pages == 10 and len(runs) == 100,
        )
    except Exception:
        out["status"] = "UNAVAILABLE"
    return out


def measured(root):
    temp = Path(os.getenv("RUNNER_TEMP", "."))
    log = temp / "xtony-runtime.jsonl"
    samples = (
        [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
    )
    paths = [
        p
        for tree in ("data", "output")
        for p in (root / tree).rglob("*")
        if p.is_file()
    ]
    files = {str(p.relative_to(root)): p.stat().st_size for p in paths}
    reports = {}
    for scope in ("market", "all"):
        path = root / "output" / scope / "report.json"
        if not path.exists():
            continue
        r = json.loads(path.read_text())
        logs = r["fetch_log"]
        reports[scope] = {
            "session": r["last_bar"],
            "reports_generated": r["generated_utc"],
            "ticker_attempts": sum(
                x["status"] != "skipped" and "cache" not in x["detail"] for x in logs
            ),
            "reused": sum("cache" in x["detail"] for x in logs),
        }
    return dict(
        processes=samples,
        tracked_data_bytes=sum(files.values()),
        files=len(files),
        largest=dict(sorted(files.items(), key=lambda i: -i[1])[:6]),
        requests_by_report=reports,
        http_request_count=None,
        billing_verified=False,
        run_id=os.getenv("GITHUB_RUN_ID"),
        generated_utc=datetime.now(timezone.utc).isoformat(),
    )


if __name__ == "__main__":
    path = Path("output/xtony/usage.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    report = collect()
    report.update(measured(Path(".")))
    if path.exists():
        prev = json.loads(path.read_text())
        if "tracked_data_bytes" in prev:
            report["size_delta_bytes"] = (
                report["tracked_data_bytes"] - prev["tracked_data_bytes"]
            )
    if report["status"] != "ESTIMATE":
        print("::warning::Repository runtime estimate unavailable")
    print("Local data bytes", report["tracked_data_bytes"])
    path.write_text(json.dumps(report, indent=2))
