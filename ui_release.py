"""Keep the Streamlit entry point and its cached presentation modules in sync."""

from importlib import import_module, reload
from threading import RLock

_lock = RLock()
_views = ("feedback_view", "decision_watch_view", "terminal_home", "learning_view", "first_five", "technical_view")


def ready(version):
    """Only refresh stale UI modules. Never re-run a scanner or clear the data cache."""
    with _lock:
        for name in _views:
            module = import_module(name)
            if getattr(module, "UI_VERSION", None) != version:
                module = reload(module)
                if getattr(module, "UI_VERSION", None) != version:
                    return False
    return True
