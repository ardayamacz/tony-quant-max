"""Offline private dashboard. No server, external scripts or public deployment."""
import html,json
from pathlib import Path
R=Path(__file__).resolve().parent
def esc(v):return html.escape(str(v if v is not None else 'N/A'))
def pct(v):return f'{v*100:.2f}%' if isinstance(v,(int,float)) else 'N/A'
def table(headers,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+esc(x)+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+esc(x)+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def section(d,title):
    parts=[f'<h2>{esc(title)}</h2>',f'<p>Oluşturulma: {esc(d.get("generated_utc"))} · Son bar: {esc(d.get("last_bar"))} · Sürüm: {esc(d.get("version"))}</p>',f'<p>Standart tarama: {len(d.get("scan",[]))}/{esc(d.get("requested_equities"))} · Kısa geçmiş: {len(d.get("short_history_scan",[]))} · Keşif testleri: {len(d.get("research",[]))} · Onaylı strateji: 0</p>']
    for key,label in [('scan','Standart momentum'),('short_history_scan','Kısa geçmiş (MA100 yok)')]:
        rows=d.get(key,[])
        if rows:parts.extend([f'<h3>{label}</h3>',table(['Hisse','Tarih','20g getiri','Göreli getiri','RSI','MA100 üzerinde'],[[r['symbol'],r['last_bar'],pct(r.get('momentum_20')),pct(r.get('relative_20')),r.get('rsi14'),r.get('above_ma100')] for r in rows])])
    for key,label in [('macro','Makro'),('ml_diagnostic','ML keşif testi'),('walk_forward','Walk-forward'),('paper','Sanal portföy'),('quality','Veri kalitesi'),('audit','Kalite denetimi'),('limitations','Sınırlamalar')]:
        if key in d:parts.append(f'<details><summary>{esc(label)}</summary><pre>{esc(json.dumps(d[key],ensure_ascii=False,indent=2))}</pre></details>')
    return ''.join(parts)
def main():
    sections=[]
    for key,title in [('market','BIST 100'),('all','BIST Tüm')]:
        p=R/'output'/key/'report.json'
        if p.exists():sections.append(section(json.loads(p.read_text()),title))
    out=R/'output'/'terminal.html';out.parent.mkdir(exist_ok=True)
    out.write_text('<!doctype html><html lang="tr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>TONY QUANT MAX</title><style>body{font:15px system-ui;background:#111827;color:#e5e7eb;margin:0 auto;padding:24px;max-width:1100px}h1,h2{color:#fff}h2{margin-top:32px}p{color:#cbd5e1}.scroll{overflow-x:auto;max-height:480px}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{padding:9px;text-align:left;border-bottom:1px solid #374151;white-space:nowrap}th{position:sticky;top:0;background:#1f2937}details{padding:12px;background:#1f2937;margin:8px 0;border-radius:8px}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style><h1>TONY QUANT MAX</h1><p>Özel araştırma raporu · Canlı terminal değildir · Veriler bağımsız olarak tam doğrulanmamıştır. Alım satım sinyali yok.</p>'+''.join(sections)+'</html>',encoding='utf-8')
if __name__=='__main__':main()
