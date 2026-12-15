import unittest
from datetime import datetime
from zoneinfo import ZoneInfo
import pandas as pd
from intraday_xtony import completed,scan_snapshot

class TestIntraday(unittest.TestCase):
    def fixtures(self):
        tz=ZoneInfo("Europe/Istanbul")
        now=datetime(2026,12,16,11,35,tzinfo=tz)
        idx=pd.DatetimeIndex(["2026-12-16 10:45","2026-12-16 11:00","2026-12-16 11:15","2026-12-16 11:30"],tz=tz)
        base={"status":"READY","session":"2026-12-15","benchmark":"XU100.IS","benchmark_close":100,"requested":575,
              "rows":[{"symbol":s,"prior_close":100,"relative_20":.1,"down_hit_rate":.6,"down_excess":.01,"median_turnover_try":2e7} for s in ["A.IS","B.IS"]]}
        frames={s:pd.DataFrame({"Close":v},index=idx) for s,v in {"XU100.IS":[100,99,99,100],"A.IS":[100,101,102,103],"B.IS":[99,99,99,110]}.items()}
        return base,frames,now
    def test_incomplete_bar_excluded(self):
        base,frames,now=self.fixtures()
        self.assertEqual(completed(frames["A.IS"],now).iloc[-1],102)
    def test_positive_only(self):
        base,frames,now=self.fixtures()
        result=scan_snapshot(base,frames,now)
        self.assertEqual(result["regime"],"DOWN")
        self.assertEqual([r["symbol"] for r in result["candidates"]],["A.IS"])
    def test_stale_baseline(self):
        base,frames,now=self.fixtures();base["session"]="2026-12-14"
        self.assertEqual(scan_snapshot(base,frames,now)["status"],"NO_FRESH_DATA")
    def test_timestamp_alignment(self):
        base,frames,now=self.fixtures();frames["A.IS"]=frames["A.IS"].iloc[:2]
        self.assertEqual(scan_snapshot(base,frames,now)["candidates"],[])
if __name__=="__main__":unittest.main()
