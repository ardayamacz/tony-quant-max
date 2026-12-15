"""Title-only classifier for user supplied KAP disclosures; not a live feed."""
import unicodedata
def normalize(s):
    return "".join(c for c in unicodedata.normalize("NFKD",s.casefold()) if not unicodedata.combining(c)).replace("ı","i")
RULES={"Finansal rapor":["finansal rapor","finansal tablo","bilanço","faaliyet raporu"],"Sermaye işlemi":["sermaye artır","sermaye azalt","bedelli","bedelsiz"],"Temettü":["kar payı","temettü","kâr dağıt"],"Pay işlemi":["geri alım","pay alım satım","pay geri"],"Sözleşme / yatırım":["iş ilişkisi","sözleşme","yatırım","ihale"],"Düzenleyici / risk":["tedbir","vbts","işlem yasağı","dava","iflas","konkordato"],"Yönetim":["yönetim kurulu","genel kurul","yönetici"],"Kredi / borçlanma":["borçlanma","kredi","finansman","tahvil"]}
def classify(title):
    t=normalize(str(title));return [k for k,v in RULES.items() if any(normalize(w) in t for w in v)] or ["Diğer / elle incele"]
