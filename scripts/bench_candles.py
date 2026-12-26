"""Isolated local renderer microbench, no network access or market-time inference."""

from pathlib import Path
import os, sqlite3, sys, gzip, hashlib, json, math, statistics
from playwright.sync_api import sync_playwright

JS = """async ({name,raw,code,n})=>{
    const container=document.getElementById('chart');
    const rows=raw.slice(0,n).map(([open, high, low, close, volume],i)=>({
        open, high, low, close, volume, timestamp:(i+1)*1000,time:i+1
    }));
    const paint=()=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)));
    const start=performance.now();
    let script=document.createElement('script');script.text=code;document.head.appendChild(script);
    const loaded=performance.now();
    let draw;
    if(name==='Plotly'){
       const layout={xaxis:{rangeslider:{visible:false},range:[n-100,n]},margin:{t:5,r:10,b:20,l:45}};
       const series=arr=>[{type:'candlestick', x:arr.map(r=>r.time),open:arr.map(r=>r.open),high:arr.map(r=>r.high),
                    low:arr.map(r=>r.low),close:arr.map(r=>r.close)}];
       draw=(a,initial)=>Plotly[initial?'newPlot':'react'](container,series(a),layout,{displayModeBar:false,staticPlot:true});
    }else if(name==='Lightweight'){
       let ch=LightweightCharts.createChart(container,{width:innerWidth,height:360});
       let s=ch.addSeries(LightweightCharts.CandlestickSeries);
       draw=a=>{s.setData(a);ch.timeScale().setVisibleLogicalRange({from:n-101,to:n-1})};
    }else{
       let ch=klinecharts.init(container);
       ch.setBarSpace(Math.max(1,(innerWidth-90)/100));
       draw=a=>{ch.applyNewData(a);ch.scrollToRealTime()};
    }
    await draw(rows,true);await paint();
    let red=performance.now();
    await draw(raw.slice(1,n+1).map(([open, high, low, close, volume],i)=>({open, high, low, close, volume,time:i+1,timestamp:(i+1)*1000})),false);
    await paint();
    const drawn=container.querySelectorAll("canvas,svg").length;
    return {initial: red-start, redraw:performance.now()-red,bundle_eval:loaded-start,drawn,overflow:document.body.scrollWidth>innerWidth};
}"""


def main(dir):
    import plotly

    db = sqlite3.connect("file:data/market.sqlite?mode=ro", uri=True)
    rows = db.execute(
        "select open,high,low,close,volume from bars order by day,symbol limit 10001"
    ).fetchall()
    assert len(rows) == 10001 and all(math.isfinite(v) for row in rows for v in row)
    paths = {
        "Plotly": Path(plotly.__file__).parent / "package_data/plotly.min.js",
        "Lightweight": dir
        / "lightweight-charts/dist/lightweight-charts.standalone.production.js",
        "KLineChart": dir / "klinecharts/dist/umd/klinecharts.min.js",
    }
    result = {
        "origin": "market.sqlite, first 10001 rows in day,symbol order, ordinal key only, no financial series",
        "input_digest": hashlib.sha256(json.dumps(rows).encode()).hexdigest(),
        "libraries": {},
    }
    with sync_playwright() as p:
        b = p.chromium.launch(
            executable_path=os.getenv("CHROMIUM", "/usr/bin/chromium"),
            headless=True,
            args=["--no-sandbox", "--disable-dev-shm-usage"],
        )
        result["chromium"] = b.version
        for name, path in paths.items():
            data = path.read_bytes()
            rec = dict(
                raw=len(data),
                gzip=len(gzip.compress(data, mtime=0)),
                sha256=hashlib.sha256(data).hexdigest(),
                runs=[],
            )
            result["libraries"][name] = rec
            for width in [1200, 390]:
                ctx = b.new_context(
                    viewport=dict(width=width, height=650),
                    is_mobile=(width == 390),
                    device_scale_factor=1,
                )
                ctx.set_offline(True)
                for size in (250, 1000, 5000, 10000):
                    measures = []
                    for _ in range(3):
                        page = ctx.new_page()
                        page.set_content(
                            '<meta name="viewport" content="width=device-width, initial-scale=1"><style>body{margin:0}#chart{height:360px;width:100%}</style><div id="chart"></div>'
                        )
                        z = page.evaluate(
                            JS,
                            dict(
                                code=data.decode(),
                                raw=rows[: size + 1],
                                n=size,
                                name=name,
                            ),
                        )
                        assert z["drawn"] > 0
                        measures.append(z)
                        page.close()
                    summary = {
                        k: dict(
                            median=statistics.median(a[k] for a in measures),
                            p95=max(a[k] for a in measures),
                        )
                        for k in ("initial", "redraw", "bundle_eval")
                    }
                    rec["runs"].append(
                        dict(width=width, size=size, samples=measures, **summary)
                    )
                    print(
                        name,
                        width,
                        size,
                        round(summary["initial"]["median"]),
                        round(summary["redraw"]["median"]),
                        flush=True,
                    )
                ctx.close()
        b.close()
    return result


if __name__ == "__main__":
    out = main(Path(sys.argv[1]))
    with open(sys.argv[2], "x") as f:
        json.dump(out, f, indent=2)
