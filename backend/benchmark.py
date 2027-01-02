"""Reproduce the two CPU examples without launching a web server."""
import json
from pathlib import Path

import tensorflow as tf

from .models import Config
from .train import train


def main():
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    for problem in ["heat", "flow"]:
        config = Config(problem=problem, device="cpu", adam=800, lbfgs=150, points=1024)
        directory = Path("examples")/problem
        result = train(config, directory)
        print(problem, json.dumps(result["metrics"]), result["elapsed"], flush=True)


if __name__ == "__main__":
    main()
