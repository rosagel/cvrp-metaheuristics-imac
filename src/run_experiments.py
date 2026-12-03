"""
run_experiments.py - Corre las 540 ejecuciones (6 instancias x 3 algoritmos x 30 semillas).

Uso:   python src/run_experiments.py                # protocolo completo
       python src/run_experiments.py --reps 3 --iters 50   # prueba rapida

Cada corrida se escribe en results/runs.csv conforme termina (si se interrumpe, al
relanzar continua donde se quedo). Las curvas de convergencia (mejor costo por iteracion)
se guardan en results/history.jsonl y el tiempo de CPU acumulado en el mismo registro.
"""
import argparse, json, os, platform, sys, time, csv
sys.path.insert(0, os.path.dirname(__file__))
from cvrp import *

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")

# Optimos (o mejores conocidos) publicados en CVRPLIB / literatura, distancia nint.
OPT = {"A-n32-k5": 784, "A-n45-k6": 944, "A-n60-k9": 1354,
       "B-n31-k5": 672, "B-n50-k8": 1312, "B-n78-k10": 1221}
INSTANCES = list(OPT)
CHECK = 100            # iteracion de corte del protocolo corto (100 iteraciones)

def load_params():
    p = os.path.join(ROOT, "results", "tuning.json")
    best = json.load(open(p))["best"]
    return best

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--iters", type=int, default=500)
    ap.add_argument("--pop", type=int, default=100)
    a = ap.parse_args()

    out = os.path.join(ROOT, "results")
    os.makedirs(out, exist_ok=True)
    params = load_params()
    env = {"python": platform.python_version(), "platform": platform.platform(),
           "processor": platform.processor() or platform.machine(),
           "cpu_count": os.cpu_count(), "iters": a.iters, "pop": a.pop, "reps": a.reps,
           "params": params, "fecha": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                env["cpu_model"] = line.split(":")[1].strip(); break
    except OSError:
        pass
    json.dump(env, open(os.path.join(out, "env.json"), "w"), indent=2)

    runs_path = os.path.join(out, "runs.csv")
    hist_path = os.path.join(out, "history.jsonl")
    done = set()
    if os.path.exists(runs_path):
        with open(runs_path) as fh:
            for r in csv.DictReader(fh):
                done.add((r["instance"], r["algo"], int(r["seed"])))
    new_file = not os.path.exists(runs_path)
    fh = open(runs_path, "a", newline="")
    wr = csv.writer(fh)
    if new_file:
        wr.writerow(["instance", "algo", "seed", "best_cost", "cost_it100", "cpu_s",
                     "cpu_s_it100", "t95", "t95_it100", "evals"])
    hf = open(hist_path, "a")

    total = len(INSTANCES) * 3 * a.reps
    k = 0
    t_start = time.time()
    for nm in INSTANCES:
        inst = read_vrp(os.path.join(ROOT, "instances", nm + ".vrp"))
        for seed in range(1, a.reps + 1):
            pop0 = initial_population(inst, a.pop, f"{nm}-{seed}")     # misma poblacion inicial
            for algo in ("AG", "PSO", "AG-PSO"):
                k += 1
                if (nm, algo, seed) in done:
                    continue
                best, bc, hist, evals, cpu, cum = timed_run(
                    algo, inst, pop0, a.iters, f"{algo}-{nm}-{seed}", **params[algo])
                assert bc == split_cost(best, inst)
                h100 = hist[:CHECK + 1]
                wr.writerow([nm, algo, seed, bc, h100[-1], round(cpu, 4),
                             round(cum[min(CHECK, len(cum) - 1)], 4),
                             t95(hist), t95(h100), evals])
                hf.write(json.dumps({"instance": nm, "algo": algo, "seed": seed,
                                     "hist": hist}) + "\n")
                fh.flush(); hf.flush()
        print(f"[{time.time() - t_start:6.0f}s] {nm} listo ({k}/{total})", flush=True)

if __name__ == "__main__":
    main()
