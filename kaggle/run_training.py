"""Kaggle GPU kernel entry point (pushed by src/kaggle_ops.py). Do not run locally.

1. finds the private BirdCount dataset under /kaggle/input and rebuilds the project
   layout in /kaggle/working/bc (config.yaml, src/, data/features/, class weights)
2. makes sure tf_keras matches Kaggle's TensorFlow (legacy Keras 2, same code path as local)
3. runs the training plan and writes everything to /kaggle/working/runs (kernel output)
"""
import glob
import os
import shutil
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version

PLAN = os.environ.get("BIRDCOUNT_PLAN", "__PLAN__")
OUT = "/kaggle/working/runs"
BC = "/kaggle/working/bc"


def find(pattern: str) -> str:
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    if not hits:
        raise FileNotFoundError(f"{pattern} not found under /kaggle/input")
    return hits[0]


# ---- 1. rebuild project layout from the dataset (works whether Kaggle kept folders or flattened)
os.makedirs(f"{BC}/data/features", exist_ok=True)
shutil.copy(find("config.yaml"), f"{BC}/config.yaml")
src_dir = os.path.dirname(find("train.py"))
shutil.copytree(src_dir, f"{BC}/src", dirs_exist_ok=True)
for pat in ("train_aug*.npz", "val*.npz", "test*.npz", "meta*.json"):   # incl. ablation variants
    for src in sorted(glob.glob(f"/kaggle/input/**/{pat}", recursive=True)):
        dst = f"{BC}/data/features/{os.path.basename(src)}"
        if not os.path.exists(dst):
            os.symlink(src, dst)
shutil.copy(find("class_weights.json"), f"{BC}/data/class_weights.json")
os.makedirs(f"{BC}/configs", exist_ok=True)
for src in glob.glob("/kaggle/input/**/ablation_*.yaml", recursive=True):
    shutil.copy(src, f"{BC}/configs/{os.path.basename(src)}")

# ---- 2. legacy Keras matching the installed TensorFlow
tfv = version("tensorflow")
mm = ".".join(tfv.split(".")[:2])
try:
    ok = version("tf_keras").startswith(mm)
except PackageNotFoundError:
    ok = False
if not ok:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"tf_keras~={mm}.0"], check=True)
os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

sys.path.insert(0, BC)
os.chdir(BC)
import tensorflow as tf  # noqa: E402

print("TensorFlow", tf.__version__, "| keras", tf.keras.__name__, "| GPUs", tf.config.list_physical_devices("GPU"), flush=True)
for g in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(g, True)

# ---- 3. train
from src import utils  # noqa: E402
from src.train import plan_jobs, run  # noqa: E402

os.makedirs(OUT, exist_ok=True)
jobs = plan_jobs(utils.load_config(), PLAN)
print(f"plan={PLAN}: {len(jobs)} jobs", flush=True)
for i, j in enumerate(jobs, 1):
    print(f"\n===== job {i}/{len(jobs)}: {j}", flush=True)
    run(out=OUT, **j)
print("\nALL JOBS DONE", flush=True)
