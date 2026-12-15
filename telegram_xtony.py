"""Optional private Telegram delivery. No credentials stored or printed."""
import os,json
from pathlib import Path
from urllib.request import Request,urlopen
from datetime import datetime
from zoneinfo import ZoneInfo

def format_message(d):
    rows=[f"XTONY | {d['session']} kapanış radarı",f"BIST 100: {d['market_return']*100:+.2f}%" if d.get("market_return") is not None else "BIST 100: veri yok",f"Aday: {len(d['candidates'])} / {d.get('fresh_equities',0)} veri alınan"]
    for r in d["candidates"]:
        rows.append(f"{r['symbol'].removesuffix('.IS')} | {r['score']:.1f} puan | {r['daily_return']*100:+.2f}% | düşüşte pozitif %{r['down_hit_rate']*100:.0f}")
    rows.extend(["https://xtonyy.streamlit.app/","Teknik araştırma adaylarıdır, onaylı alım sinyali değildir."])
    return "\n".join(rows)
def main():
    token=os.environ.get("TELEGRAM_BOT_TOKEN");chat=os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat:raise SystemExit("Telegram secrets are not configured. Nothing sent.")
    p=Path(__file__).resolve().parent/"output"/"xtony"/"latest.json"
    d=json.loads(p.read_text())
    today=datetime.now(ZoneInfo("Europe/Istanbul")).date().isoformat()
    if d.get("session")!=today or d.get("status")!="CANDIDATES" or not d.get("candidates"):
        print("No fresh candidate report. Nothing sent.");return
    payload=json.dumps({"chat_id":chat,"text":format_message(d),"disable_web_page_preview":True}).encode()
    req=Request("https://api.telegram.org/bot"+token+"/sendMessage",data=payload,headers={"Content-Type":"application/json"},method="POST")
    try:
        with urlopen(req,timeout=15) as r:result=json.loads(r.read(65536))
        if not result.get("ok"):raise ValueError("send rejected")
    except Exception:
        raise SystemExit("Telegram send failed. Check bot permission and secret configuration.") from None
    print("Telegram delivered.")
if __name__=="__main__":main()
