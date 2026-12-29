import unittest
from datetime import date, datetime
from unittest.mock import Mock
from zoneinfo import ZoneInfo
import pandas as pd
from intraday_xtony import completed,scan_snapshot,recovery_baseline,prior_daily,intraday_reference
from market_rules import prior_session
from bist_daily import source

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

    def daily_fixture(self):
        _,_,now=self.fixtures()
        day=prior_session(now.date())
        days=[day]
        for _ in range(61):
            days.append(prior_session(date.fromisoformat(days[-1])))
        dates=pd.to_datetime(days[::-1])
        def daily(close):
            return pd.DataFrame({"Open":close,"High":[v+1 for v in close],"Low":[v-1 for v in close],
                "Close":close,"Adj Close":close,"Volume":1_000_000},index=dates)
        index=daily([100-i*.1 for i in range(62)])
        stock=daily([100+i for i in range(62)])
        feed=pd.concat({"XU100.IS":index,"A.IS":stock},axis=1)
        bar=dict(o=161.,h=162.,l=160.,c=161.,prev=160.,action="",suspended=False,v=1_000_000)
        return now,dict(day=day,url=source(day),bars={"A.IS":bar},digest="test"),feed

    def test_recovery_requires_previous_session_and_no_future_input(self):
        now,m,feed=self.daily_fixture()
        feed.loc[pd.Timestamp(now.date())]=9999.
        fetch=Mock(return_value=feed)
        rec=recovery_baseline(now,["A.IS"],"XU100.IS",m,fetch)
        self.assertEqual(rec["session"],m["day"])
        self.assertEqual(rec["recovery"],"INTRADAY_ONLY")
        self.assertEqual(rec["matched"],1)
        self.assertEqual(rec["rows"][0]["prior_close"],161.)
        self.assertEqual(fetch.call_args.kwargs["end"],now.date().isoformat())
        self.assertEqual(fetch.call_args.kwargs["interval"],"1d")
        self.assertIs(intraday_reference(None,rec,now,fetch),rec)
        fetch.assert_called_once()

    def test_recovery_rejects_changed_close_and_bad_timestamps(self):
        now,m,feed=self.daily_fixture()
        fetch=Mock(return_value=feed)
        with self.assertRaises(ValueError):
            recovery_baseline(now,["A.IS"],"XU100.IS",dict(m,day="2026-12-14"),fetch)
        fetch.assert_not_called()
        m["bars"]["A.IS"]["c"]=158.
        with self.assertRaisesRegex(ValueError,"0/1"):
            recovery_baseline(now,["A.IS"],"XU100.IS",m,fetch)
        self.assertEqual(feed["A.IS"]["Close"].iloc[-1],161.)
        self.assertIsNone(prior_daily(feed["A.IS"].iloc[:-1],m["day"]))
        self.assertIsNone(prior_daily(pd.concat([feed,feed.iloc[[-1]]])["A.IS"],m["day"]))
if __name__=="__main__":unittest.main()
