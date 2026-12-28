#!/usr/bin/env python3
"""Recommend a first reconstruction method from prediction semantics."""
import argparse, json
MAP={"binary":"connected-components","membrane":"seeded-watershed","boundary":"seeded-watershed","affinity":"affinity-watershed-or-agglomeration","semantic":"connected-components-or-watershed","center-mask":"seeded-watershed","watershed":"multicut-or-agglomeration"}
def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("prediction_kind",choices=sorted(MAP)); a=p.parse_args()
    print(json.dumps({"prediction_kind":a.prediction_kind,"recommended_start":MAP[a.prediction_kind],"requires_validation_roi":True},indent=2)); return 0
if __name__ == "__main__": raise SystemExit(main())
