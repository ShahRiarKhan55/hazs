import os

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("HAZS_DATA_DIR", os.path.join(ROOT, "data", "artix7"))
HOST_DATA_DIR = os.environ.get("HAZS_HOST_DATA_DIR", os.path.join(ROOT, "data", "host2018"))
HOST_CONFIG = os.environ.get("HAZS_HOST_CONFIG", "room_D10ms")
OUT_DIR = os.environ.get("HAZS_OUT_DIR", os.path.join(ROOT, "outputs"))

SEEDS = list(range(10, 201, 10))
SEEDS_REGRESSOR = list(range(10, 101, 10))
SEEDS_GRID = [10, 20, 30, 40, 50]
SEEDS_CONVERGENCE = [10, 20, 30, 40, 50, 42]
WORKERS = 12
