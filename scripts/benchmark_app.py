"""Local Streamlit AppTest wall times. Excludes browser, network and dependency installation."""

import json, resource, statistics, subprocess, sys, time, math
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def child():
    from streamlit.testing.v1 import AppTest

    cpu = time.process_time()

    def run(a):
        t = time.perf_counter()
        a.run(timeout=60)
        if a.exception:
            raise RuntimeError(a.exception[0].message)
        return (time.perf_counter() - t) * 1000

    a = AppTest.from_file(str(Path("app.py").resolve()))
    cold = run(a)
    warm = [run(a) for _ in range(3)]
    code = """import json
from chart_xtony import chart_view
data=json.load(open('output/xtony/latest.json'))
chart_view(data['candidates'][0],data['session'])
"""
    c = AppTest.from_string(code)
    chart = [run(c) for _ in range(4)]
    assert len(c.get("plotly_chart")) == 1
    print(
        json.dumps(
            dict(
                cold_ms=[cold],
                warm_ms=warm,
                chart_first_ms=chart[:1],
                chart_warm_ms=chart[1:],
                cpu_s=[time.process_time() - cpu],
                peak_mib=[resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024],
            )
        )
    )


if __name__ == "__main__":
    if "--child" in sys.argv:
        child()
    else:
        data = [
            json.loads(
                subprocess.check_output(
                    [sys.executable, __file__, "--child"], text=True
                )
                .strip()
                .splitlines()[-1]
            )
            for _ in range(7)
        ]
        out = {}
        for k in data[0]:
            x = [v for d in data for v in d[k]]
            out[k] = dict(
                n=len(x),
                median=statistics.median(x),
                p95=sorted(x)[math.ceil(0.95 * len(x)) - 1],
                samples=x,
            )
        print(json.dumps(out))
