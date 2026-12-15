"""Candidate-only offline XTONY view, private artifact."""
import json,html
from pathlib import Path
R=Path(__file__).resolve().parent
def e(v):return html.escape(str(v if v is not None else 'N/A'))
def main():
    p=R/'output'/'xtony'/'latest.json'
    out=R/'output'/'terminal.html';out.parent.mkdir(exist_ok=True)
    if not p.exists():
        body='<p>İlk XTONY taraması henüz kaydedilmedi.</p>'
    else:
        r=json.loads(p.read_text())
        m=r.get('market_return')
        body=f'<p>Seans: {e(r.get("session"))} · Oluşturulma: {e(r.get("generated_utc"))} UTC</p><p>BIST 100: {e(f"{m*100:+.2f}%" if m is not None else None)} · Piyasa: {e(r.get("regime"))} · Tarama: {e(r.get("fresh_equities"))}/{e(r.get("requested"))}</p>'
        rows=r.get('candidates',[])
        if rows:
            body+='<div class="scroll"><table><thead><tr><th>Hisse</th><th>Puan</th><th>Günlük</th><th>BIST farkı</th><th>20g göreli</th><th>Düşüş günü pozitif</th><th>Ciro</th></tr></thead><tbody>'
            for x in rows:
                vals=[x['symbol'],f"{x['score']:.1f}",f"{x['daily_return']*100:+.2f}%",f"{x['daily_excess']*100:+.2f} yp",f"{x['relative_20']*100:+.2f} yp",f"{x['down_hit_rate']*100:.0f}%",f"{x['median_turnover_try']/1e6:.1f} mn TL"]
                body+='<tr>'+''.join('<td>'+e(v)+'</td>' for v in vals)+'</tr>'
            body+='</tbody></table></div>'
        else:body+='<p>Kriterleri geçen aday yok veya veri güncel değil.</p>'
        body+='<details><summary>Seçim kuralları ve sınırlamalar</summary><pre>'+e(json.dumps({'rules':r.get('rules'),'limitations':r.get('limitations')},ensure_ascii=False,indent=2))+'</pre></details>'
    out.write_text('<!doctype html><html lang="tr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>XTONY</title><style>body{font:16px system-ui;background:#111827;color:#e5e7eb;max-width:1100px;margin:auto;padding:24px}h1{color:white}p{color:#cbd5e1}.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse}td,th{padding:12px;text-align:left;border-bottom:1px solid #374151;white-space:nowrap}details{margin-top:24px}pre{white-space:pre-wrap}</style><h1>XTONY | Direnç radarı</h1><p>Bu dosya tarihli bir araştırma raporudur, canlı terminal veya alım sinyali değildir.</p>'+body+'</html>',encoding='utf-8')
if __name__=='__main__':main()
