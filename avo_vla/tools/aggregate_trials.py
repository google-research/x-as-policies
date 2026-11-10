# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Aggregate multi-trial AVO evaluation results and compute mean ± std."""

import json
import glob
import numpy as np
from pathlib import Path
from typing import List, Dict, Any


def aggregate_task_trials(results_pattern: str) -> Dict[str, Any]:
    """Load JSON result files matching pattern and compute statistics."""
    files = sorted(glob.glob(results_pattern))
    if not files:
        return {"error": f"No files matching pattern: {results_pattern}"}

    rates = []
    total_eps = []
    total_succ = []
    trial_data = []

    for fpath in files:
        with open(fpath, "r") as f:
            data = json.load(f)
        succ = data.get("successes", 0)
        eps = data.get("episodes", 0)
        rate = data.get("success_rate", 0.0)
        rates.append(rate)
        total_eps.append(eps)
        total_succ.append(succ)
        trial_data.append({
            "file": fpath,
            "success_rate": rate,
            "successes": succ,
            "episodes": eps,
            "timestamp": data.get("timestamp")
        })

    mean_rate = float(np.mean(rates))
    std_rate = float(np.std(rates, ddof=1)) if len(rates) > 1 else 0.0

    return {
        "num_trials": len(rates),
        "mean_success_rate": mean_rate,
        "std_success_rate": std_rate,
        "formatted": f"{mean_rate:.2f} ± {std_rate:.2f}%",
        "trial_rates": rates,
        "trials": trial_data
    }


if __name__ == "__main__":
    import sys
    pattern = sys.argv[1] if len(sys.argv) > 1 else "runs/avo_results/BinFill_transfer_*.json"
    res = aggregate_task_trials(pattern)
    print(json.dumps(res, indent=2))
