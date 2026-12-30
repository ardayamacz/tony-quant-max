from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
import tempfile

import technical_view as tv
from feedback_store import freeze

ROOT = Path(__file__).resolve().parents[1]/"output/xtony"
DAY = "2026-12-29"


class TechnicalView(TestCase):
    def test_real_preview_must_never_enter_forward_results(self):
        d = tv.published(ROOT, DAY)
        self.assertEqual(d['evidence'],'PREVIEW')
        self.assertEqual((d['fresh'], d['complete'], d['eligible']), (574,554,24))
        self.assertEqual(d['picks'], [k+'.IS' for k in ('YUNSA','SAHOL','ENKAI','BKRGY','TRGYO')])
        html=tv.grid(d)
        self.assertIn("Geriye dönük deneme",html)
        self.assertNotIn("RTALB",html)
        self.assertNotIn("DMRGD",html)
        r=next(x for x in d["rows"] if x["symbol"]=="RTALB.IS")
        self.assertAlmostEqual(r['rsi14'],88.17,places=2)
        self.assertEqual(set(r["failed"]),{'ceiling','above8','hot_week'})
        with patch.object(tv,'st') as view:
            tv.outcomes(ROOT,DAY)
            view.selectbox.assert_not_called()
            self.assertIn("bekleniyor",view.caption.call_args.args[0])

    def test_data_source_missing_never_substitutes_archive(self):
        with tempfile.TemporaryDirectory() as temp,patch.object(tv,"st") as view:
            root=Path(temp)
            tv.daily(root,DAY)
            view.html.assert_not_called()
            view.warning.assert_called_once()
            freeze(root/'technical_v1'/f'preview-{DAY}.json.gz',dict(day='2025-01-01'))
            tv.daily(root,DAY)
            view.html.assert_not_called()
            self.assertEqual(view.warning.call_count,2)
