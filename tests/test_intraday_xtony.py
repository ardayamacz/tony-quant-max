import unittest
from datetime import date, datetime
from unittest.mock import Mock
from zoneinfo import ZoneInfo
import pandas as pd
from intraday_xtony import completed,scan_snapshot,recovery_baseline,prior_daily,intraday_reference,fetch_intraday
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

    def test_retry_only_missing_and_misaligned_bars_serially(self):
        base,frames,now=self.fixtures()
        bulk=pd.concat({"XU100.IS":frames["XU100.IS"],"A.IS":frames["A.IS"].iloc[:2]},axis=1)
        download=Mock(side_effect=[bulk,frames["A.IS"],pd.concat({"B.IS":frames["B.IS"]},axis=1)])
        actual,errors,retries=fetch_intraday(base,now,download)
        self.assertEqual((retries,errors),(["A.IS","B.IS"],[]))
        self.assertTrue(all(c.kwargs["threads"] is False for c in download.call_args_list[1:]))
        self.assertEqual(scan_snapshot(base,actual,now),scan_snapshot(base,frames,now))

    def test_locked_cache_retry_requires_fresh_benchmark_and_same_interval(self):
        base,frames,now=self.fixtures()
        download=Mock(side_effect=[RuntimeError("database is locked"),frames["XU100.IS"],
                                  frames["A.IS"].iloc[-1:],frames["B.IS"]])
        actual,errors,retries=fetch_intraday(base,now,download)
        self.assertEqual(retries,["XU100.IS","A.IS","B.IS"])
        self.assertEqual(errors,["database is locked"])
        self.assertEqual(scan_snapshot(base,actual,now)["fresh_equities"],1)
        self.assertNotIn("A.IS",actual)

    def test_throttling_or_missing_benchmark_stops_retries(self):
        base,frames,now=self.fixtures()
        for missing,count in ((RuntimeError("429"),1),(pd.DataFrame(),2)):
            download=Mock(side_effect=[missing,pd.DataFrame()])
            actual,errors,_=fetch_intraday(base,now,download)
            self.assertEqual(download.call_count,count)
            self.assertEqual(scan_snapshot(base,actual,now)["status"],"NO_FRESH_DATA")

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

    def test_replay_uses_full_prior_panel_and_never_creates_a_forecast(self):
        import json
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from unittest.mock import patch
        from feedback_store import read, digest
        from replay_xtony import reconstruct, verify, book_path, staged_replay
        now, market, feed = self.daily_fixture()
        day = market["day"]
        market["digest"] = "a" * 64
        feed.loc[pd.Timestamp(now.date())] = 9999.
        panel = {}
        ref = recovery_baseline(now, ["A.IS"], "XU100.IS", market, Mock(return_value=feed), panel=panel)
        stamp = now.isoformat()
        args = [day, ["A.IS"], "XU100.IS", panel, market["digest"], stamp]
        book = verify(reconstruct(*args), day)
        self.assertEqual(book["candidates"][0]["close_try"], 161.)
        self.assertEqual(book["rows"][0]["rank"], 1)
        self.assertFalse(book["forward"])
        with self.assertRaises(ValueError):
            verify(dict(book, origin="TRUE_FORWARD"), day)
        panel["A.IS"].loc[str(now.date())] = 1.
        with self.assertRaises(ValueError):
            reconstruct(*args)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "output" / "xtony"
            out.mkdir(parents=True)
            (root / "universe_all.json").write_text('{"symbols":["A.IS"]}')
            (root / "config.json").write_text('{"benchmark":"XU100.IS"}')
            (out / "archive.json").write_text('{"actual":{}}')
            (out / "history.json").write_text('{"baskets":[]}')
            (out / "intraday.json").write_text(json.dumps(dict(session=str(now.date()), prior_session=day,
                recovered_reference=ref, reference_hash=digest([["A.IS"], ref]))))
            get = Mock(return_value=feed)
            old = dict(ref, session=prior_session(date.fromisoformat(day)))
            with patch("bist_daily.download", return_value=market), patch("replay_xtony.utc", return_value=stamp):
                self.assertEqual(intraday_reference(root, old, now, get), ref)
                self.assertEqual(intraday_reference(root, old, now, get), ref)
            get.assert_called_once()
            self.assertEqual(staged_replay(out), book_path(out, day))
            stored = read(book_path(out, day))
            self.assertEqual(stored.pop("prices")["day"], day)
            self.assertEqual(stored, book)
            self.assertFalse((out / "feedback_v1").exists())
            self.assertEqual(json.loads((out / "archive.json").read_text()), {"actual": {}})
            (out / "archive.json").write_text(json.dumps({"actual": {day: {}}}))
            self.assertIsNone(staged_replay(out))

    def test_retry_and_additive_replay_never_overwrite_initial_panel(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from datetime import timedelta
        from replay_xtony import save, book_path, latest, needs_panel, validate_extension
        from feedback_store import digest
        now, market, feed = self.daily_fixture()
        day = market["day"]
        market["digest"] = "b" * 64
        syms = [f"S{i}.IS" for i in range(10)]
        market["bars"] = {s: market["bars"]["A.IS"] for s in syms}
        group = pd.concat({"XU100.IS": feed["XU100.IS"], **{s: feed["A.IS"] for s in syms[:-1]}}, axis=1)
        get = Mock(side_effect=[group, feed["A.IS"]])
        panel = {}
        ref = recovery_baseline(now, syms, "XU100.IS", market, get, panel=panel)
        self.assertEqual(ref["matched"], 10)
        self.assertIs(get.call_args.kwargs["threads"], False)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "archive.json").write_text('{"actual":{}}')
            (root / "history.json").write_text('{"baskets":[]}')
            with patch("replay_xtony.utc", side_effect=[now.isoformat(), (now+timedelta(minutes=5)).isoformat()]):
                save(root, day, syms, "XU100.IS", {s:f for s,f in panel.items() if s!=syms[-1]}, market)
                before = book_path(root, day).read_bytes()
                original = latest(root, day)
                self.assertTrue(needs_panel(root, day, ref))
                save(root, day, syms, "XU100.IS", panel, market)
            self.assertFalse(needs_panel(root, day, ref))
            self.assertEqual(book_path(root, day).read_bytes(), before)
            second = latest(root, day)
            self.assertEqual(second["previous"], digest(original))
            self.assertEqual(second["fresh_equities"], 10)
            with self.assertRaises(ValueError):
                validate_extension(original, dict(second, thb="x" * 64))
if __name__=="__main__":unittest.main()
