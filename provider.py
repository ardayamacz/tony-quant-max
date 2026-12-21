"""Process-wide Yahoo limits. Bound individual requests even when yfinance hides errors."""
from functools import lru_cache
from threading import RLock
from time import monotonic


class RateLimited(RuntimeError):
    pass


class Breaker:
    def __init__(self, clock=monotonic):
        self.clock, self.until, self.lock = clock, 0., RLock()

    def check(self):
        with self.lock:
            if self.clock() < self.until:
                raise RateLimited("HTTP 429 · Yahoo sorguları geçici olarak durduruldu")

    def trip(self, seconds=300):
        with self.lock:
            self.until = max(self.until, self.clock()+max(300,seconds))

    def observe(self, exc):
        msg = (type(exc).__name__ + str(exc)).lower().replace(" ", "")
        if "429" in msg or "ratelimit" in msg or "toomanyrequests" in msg:
            self.trip()
            raise RateLimited("HTTP 429") from exc


YAHOO = Breaker()


@lru_cache(maxsize=1)
def session():
    from curl_cffi.requests import Session

    class Bounded(Session):
        def request(self, *args, **kwargs):
            YAHOO.check()
            timeout = kwargs.get("timeout")
            kwargs["timeout"] = min(timeout, 5.) if isinstance(timeout,(int,float)) and timeout>0 else 5.
            response = super().request(*args, **kwargs)
            if response.status_code == 429:
                after = response.headers.get("Retry-After","")
                YAHOO.trip(int(after) if after.isdigit() else 300)
                raise RateLimited("HTTP 429")
            return response

    return Bounded()


def ticker(symbol):
    import yfinance as yf
    YAHOO.check()
    return yf.Ticker(symbol, session=session())


def download(*args, **kwargs):
    import yfinance as yf
    YAHOO.check()
    data = yf.download(*args, session=session(), **kwargs)
    YAHOO.check()
    return data
