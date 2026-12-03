"""Calibracion ligera de hiperparametros en instancias DISTINTAS a las de prueba
(A-n36-k5 y B-n44-k7), con semillas distintas (101-105) y el mismo presupuesto para todos."""
import sys, os, itertools, statistics, json
sys.path.insert(0, os.path.dirname(__file__))
from cvrp import *

HERE = os.path.dirname(__file__)
TUNE = ["A-n36-k5", "B-n44-k7"]
SEEDS = range(101, 106)
ITERS, POP = 300, 100

def score(name, **kw):
    vals = []
    for nm in TUNE:
        inst = read_vrp(os.path.join(HERE, "..", "instances", nm + ".vrp"))
        for s in SEEDS:
            pop0 = initial_population(inst, POP, f"tune-{nm}-{s}")
            _, bc, _, _, _, _ = timed_run(name, inst, pop0, ITERS, f"tune-{name}-{nm}-{s}", **kw)
            vals.append(bc / {"A-n36-k5": 799, "B-n44-k7": 909}[nm])
    return statistics.mean(vals)

if __name__ == "__main__":
    res = {"AG": {}, "PSO": {}, "AG-PSO": {}}
    for pm in (0.2, 0.5, 1.0):
        res["AG"][f"pm={pm}"] = score("AG", pm=pm); print("AG", pm, res["AG"][f"pm={pm}"], flush=True)
    for w, c in itertools.product((0.3, 0.6), (0.5, 1.0, 2.0)):
        k = f"w={w},c={c}"
        res["PSO"][k] = score("PSO", w=w, c1=c, c2=c); print("PSO", k, res["PSO"][k], flush=True)
    bpm = min(res["AG"], key=res["AG"].get); bps = min(res["PSO"], key=res["PSO"].get)
    pm = float(bpm.split("=")[1]); w = float(bps.split(",")[0].split("=")[1]); c = float(bps.split("c=")[1])
    res["AG-PSO"]["usa mejores AG y PSO"] = score("AG-PSO", pm=pm, w=w, c1=c, c2=c)
    res["best"] = {"AG": {"pm": pm}, "PSO": {"w": w, "c1": c, "c2": c}, "AG-PSO": {"pm": pm, "w": w, "c1": c, "c2": c}}
    print(res["best"], res["AG-PSO"])
    json.dump(res, open(os.path.join(HERE, "..", "results", "tuning.json"), "w"), indent=2)
