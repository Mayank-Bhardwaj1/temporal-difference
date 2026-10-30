"""
Build artifacts/<source>.npz from raw CSVs.

  python scripts/build_artifacts.py --source kuairec --data-dir data/KuaiRec/data
  python scripts/build_artifacts.py --source synthetic
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tdrec import ARTIFACTS
from tdrec.config import ALSConfig
from tdrec.data import build_artifacts

p = argparse.ArgumentParser()
p.add_argument("--source", choices=["kuairec", "synthetic"], required=True)
p.add_argument("--data-dir", default=None, help="folder containing big_matrix.csv, small_matrix.csv, item_categories.csv")
p.add_argument("--factors", type=int, default=ALSConfig.factors)
p.add_argument("--iterations", type=int, default=ALSConfig.iterations)
p.add_argument("--mode", choices=["auto", "implicit", "explicit"], default="auto")
a = p.parse_args()

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if a.source == "synthetic":
    from tdrec.synthetic import make_synthetic_kuairec
    data_dir = make_synthetic_kuairec(os.path.join(root, "data", "synthetic"))
else:
    data_dir = a.data_dir or os.path.join(root, "data", "KuaiRec", "data")
os.makedirs(os.path.dirname(ARTIFACTS[a.source]), exist_ok=True)
build_artifacts(data_dir, ARTIFACTS[a.source], ALSConfig(mode=a.mode, factors=a.factors, iterations=a.iterations))
