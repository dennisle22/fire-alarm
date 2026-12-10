"""Fire and smoke detection system."""
__version__ = "1.0.0"

from .alerting import Alert, AlertState, AlertTracker
from .backends import Detection, load_detector

__all__ = ["Alert", "AlertState", "AlertTracker", "Detection", "load_detector"]
