#!/usr/bin/env python3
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

"""Read schema-v2 and legacy summaries without mixing unknown provenance into scores."""
import argparse
import json
from pathlib import Path

def summarize_runs(root):
    rows=[]
    for path in sorted(Path(root).rglob("*.json")):
        if any(part in ("traces","experiments","candidates") for part in path.relative_to(root).parts):
            continue
        try:
            data=json.loads(path.read_text())
        except (ValueError,OSError):
            continue
        if not isinstance(data,dict) or not ("success_rate" in data or "best_score" in data):
            continue
        v2=data.get("schema_version")==2
        config=data.get("config",data.get("protocol",{}))
        records=data.get("episode_results",[])
        per_seed={}
        for record in records:
            key=str(record.get("policy_seed","unknown"))
            item=per_seed.setdefault(key,{"successes":0,"valid":0,"errors":0})
            if record.get("status") in ("success","failure"):
                item["valid"]+=1
                item["successes"]+=bool(record.get("success"))
            else:
                item["errors"]+=1
        rows.append({"file":str(path),"schema_version":data.get("schema_version","legacy"),
            "task":data.get("task"),"policy":data.get("policy",config.get("policy","unknown")),
            "arm":config.get("experiment_arm",config.get("strategy","unknown")),
            "dataset":data.get("dataset","unknown"),"oracle":data.get("oracle",config.get("oracle","unknown")),
            "status":data.get("status","unknown"),"usage":data.get("usage","unknown"),
            "success_rate":data.get("success_rate"),"search_best_score":data.get("best_score"),
            "eligible_for_comparison":v2 and data.get("status")=="completed" and data.get("metrics",{}).get("complete",False),
            "per_seed":per_seed, "provenance":"recorded" if v2 else "unknown; descriptive only"})
    return rows

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    args=parser.parse_args()
    print(json.dumps(summarize_runs(args.root),indent=2))
