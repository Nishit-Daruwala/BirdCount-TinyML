"""Poll the Kaggle training kernel until it finishes or fails (run in the background)."""
import sys
import time

sys.path.insert(0, ".")
from src.kaggle_ops import KERNEL_SLUG, kaggle, username  # noqa: E402

ref = f"{username()}/{KERNEL_SLUG}"
last, t0 = None, time.time()
while True:
    s = kaggle("kernels", "status", ref, check=False)
    state = s.split("status")[-1].strip(' "\n') if "status" in s else s
    if state != last:
        print(f"[{(time.time() - t0) / 60:5.1f} min] {s}", flush=True)
        last = state
    low = s.lower()
    if any(k in low for k in ("complete", "error", "cancel")):
        break
    time.sleep(60)
