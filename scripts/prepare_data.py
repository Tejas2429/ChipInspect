import argparse
import json
from pathlib import Path

from core.dataset import prepare

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path("data/DeepPCB"))
    parser.add_argument("--output", type=Path, default=Path("data/pcb"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = prepare(args.source, args.output, args.seed)
    print(json.dumps({k: v for k, v in result.items() if k != "splits"}, indent=2))
