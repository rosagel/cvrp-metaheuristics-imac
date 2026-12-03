"""
analyze.py - Lee results/runs.csv y history.jsonl y produce:
  results/summary_{it100,final}.csv      medias, desviaciones, gaps, tiempos
  results/stats.json                     pruebas de Wilcoxon (Holm), Friedman, tamanos de efecto, hipotesis
  figures/convergencia.pdf/png           curvas de convergencia (brecha vs iteracion)
  figures/boxplot_gap.pdf/png            dispersion del gap final
  figures/tiempo.pdf/png                 tiempo de CPU por algoritmo
  results/tabla_*.tex                    tablas listas para \\input{} en LaTeX
"""
import json, os, sys, math, itertools
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
RES, FIG = os.path.join(ROOT, "results"), os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)
sys.path.insert(0, HERE)
from run_experiments import OPT, INSTANCES

ALGOS = ["AG", "PSO", "AG-PSO"]
LABEL = {"AG": "AG estándar", "PSO": "PSO discreto", "AG-PSO": "Híbrido AG-PSO"}
COL = {"AG": "#1f77b4", "PSO": "#d62728", "AG-PSO": "#2ca02c"}

df = pd.read_csv(os.path.join(RES, "runs.csv"))
df["opt"] = df.instance.map(OPT)
df["gap"] = (df.best_cost - df.opt) / df.opt * 100
df["gap100"] = (df.cost_it100 - df.opt) / df.opt * 100
n_reps = df.seed.nunique()

def fmt(m, s, d=1):
    return f"{m:.{d}f} $\\pm$ {s:.{d}f}"

# ---------------------------------------------------------------- resumen
def summary(costcol, gapcol, timecol, convcol):
    g = df.groupby(["instance", "algo"])
    out = g.agg(cost_mean=(costcol, "mean"), cost_sd=(costcol, "std"), cost_min=(costcol, "min"),
                gap_mean=(gapcol, "mean"), gap_sd=(gapcol, "std"), gap_min=(gapcol, "min"),
                t_mean=(timecol, "mean"), t_sd=(timecol, "std"),
                conv_mean=(convcol, "mean"), conv_sd=(convcol, "std")).reset_index()
    out["opt"] = out.instance.map(OPT)
    return out

S100 = summary("cost_it100", "gap100", "cpu_s_it100", "t95_it100")
SF = summary("best_cost", "gap", "cpu_s", "t95")
S100.to_csv(os.path.join(RES, "summary_it100.csv"), index=False)
SF.to_csv(os.path.join(RES, "summary_final.csv"), index=False)

def latex_table(S, caption, label, path, itlabel):
    rows = []
    for inst in INSTANCES:
        first = True
        for a in ALGOS:
            r = S[(S.instance == inst) & (S.algo == a)].iloc[0]
            best = S[S.instance == inst].gap_mean.min() == r.gap_mean
            gap = fmt(r.gap_mean, r.gap_sd, 2)
            if best:
                gap = "\\textbf{" + gap + "}"
            rows.append(" & ".join([
                (f"\\multirow{{3}}{{*}}{{{inst}}}" if first else ""),
                (f"\\multirow{{3}}{{*}}{{{int(r.opt)}}}" if first else ""),
                LABEL[a], fmt(r.cost_mean, r.cost_sd, 1), f"{int(r.cost_min)}", gap,
                fmt(r.t_mean, r.t_sd, 2), f"{r.conv_mean:.0f}"]) + " \\\\")
            first = False
        rows.append("\\midrule")
    rows = rows[:-1]
    tex = ("\\begin{table}[htbp]\n\\centering\\small\n"
           f"\\caption{{{caption}}}\n\\label{{{label}}}\n"
           "\\begin{tabular}{llccccrr}\n\\toprule\n"
           "Instancia & $Z^{*}$ & Algoritmo & Costo medio $\\pm$ DE & Mejor & Brecha media (\\%) $\\pm$ DE & CPU (s) $\\pm$ DE & $t_{95}$ \\\\\n"
           "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"
           f"\\\\[2pt]\\parbox{{0.97\\linewidth}}{{\\footnotesize\\emph{{Nota.}} {itlabel} "
           f"Medias y desviaciones estándar (DE) de {n_reps} réplicas independientes por celda. "
           "$Z^{*}$: óptimo o mejor valor conocido (CVRPLIB). Negritas: menor brecha media de la instancia. "
           "$t_{95}$: iteración en que se logra el 95\\,\\% de la mejora total. Elaboración propia.}\n"
           "\\end{table}\n")
    open(path, "w").write(tex)

latex_table(S100, f"Resultados tras 100 iteraciones (protocolo corto).", "tab:res100",
            os.path.join(RES, "tabla_it100.tex"), "Corte a las 100 iteraciones de la misma corrida.")
latex_table(SF, f"Resultados tras 500 iteraciones (protocolo completo).", "tab:resfinal",
            os.path.join(RES, "tabla_final.tex"), "Corrida completa de 500 iteraciones.")

# ---------------------------------------------------------------- estadistica
def wide(col):
    return df.pivot_table(index=["instance", "seed"], columns="algo", values=col).reset_index()

def holm(pvals):
    idx = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    run = 0
    for rank, i in enumerate(idx):
        run = max(run, (m - rank) * pvals[i])
        adj[i] = min(1.0, run)
    return adj

def cliffs(x, y):
    x, y = np.asarray(x), np.asarray(y)
    gt = sum((xi < y).sum() for xi in x)   # x menor (mejor) que y
    lt = sum((xi > y).sum() for xi in x)
    return (gt - lt) / (len(x) * len(y))

stats_out = {"n_reps": int(n_reps)}
pairs = [("AG", "PSO"), ("AG", "AG-PSO"), ("AG-PSO", "PSO")]
for tag, col, tcol in [("it100", "cost_it100", "cpu_s_it100"), ("final", "best_cost", "cpu_s")]:
    W, WT = wide(col), wide(tcol)
    block = {"wilcoxon_cost": [], "wilcoxon_time": [], "global": {}}
    for kind, WW, key in (("cost", W, "wilcoxon_cost"), ("time", WT, "wilcoxon_time")):
        recs = []
        for (a, b) in pairs:
            for inst in INSTANCES:
                sub = WW[WW.instance == inst]
                x, y = sub[a].values, sub[b].values
                try:
                    st = stats.wilcoxon(x, y, alternative="two-sided")
                    p, v = float(st.pvalue), float(st.statistic)
                except ValueError:       # diferencias todas cero
                    p, v = 1.0, 0.0
                recs.append({"a": a, "b": b, "instance": inst, "p": p, "W": v,
                             "median_diff": float(np.median(x - y)),
                             "cliffs_delta": float(cliffs(x, y)) if kind == "cost" else None,
                             "mean_a": float(x.mean()), "mean_b": float(y.mean()),
                             "rel_diff_pct": float((x.mean() - y.mean()) / y.mean() * 100)})
        adj = holm([r["p"] for r in recs])
        for r, ap in zip(recs, adj):
            r["p_holm"] = float(ap)
        block[key] = recs
    # prueba global entre instancias (n = 6 bloques): Friedman y Wilcoxon sobre medias por instancia
    M = df.groupby(["instance", "algo"])[col].mean().unstack()
    gaps = M.div(pd.Series(OPT), axis=0)
    fr = stats.friedmanchisquare(*[gaps[a] for a in ALGOS])
    block["global"]["friedman"] = {"chi2": float(fr.statistic), "p": float(fr.pvalue),
                                    "mean_rank": dict(zip(ALGOS, gaps.rank(axis=1).mean().tolist()))}
    for (a, b) in pairs:
        try:
            st = stats.wilcoxon(gaps[a], gaps[b], alternative="two-sided")
            block["global"][f"wilcoxon_{a}_vs_{b}"] = {"W": float(st.statistic), "p": float(st.pvalue)}
        except ValueError:
            pass
    T = df.groupby(["instance", "algo"])[tcol].mean().unstack()
    block["global"]["time_ratio_AG_vs_PSO_pct"] = float(((T["AG"] / T["PSO"] - 1) * 100).mean())
    block["global"]["time_ratio_AG_vs_PSO_by_instance"] = ((T["AG"] / T["PSO"] - 1) * 100).round(2).to_dict()
    block["global"]["time_ratio_HYB_vs_AG_pct"] = float(((T["AG-PSO"] / T["AG"] - 1) * 100).mean())
    block["global"]["time_ratio_HYB_vs_PSO_pct"] = float(((T["AG-PSO"] / T["PSO"] - 1) * 100).mean())
    # hibrido: reduccion de la brecha respecto a AG y PSO
    Gm = df.groupby(["instance", "algo"])["gap" if tag == "final" else "gap100"].mean().unstack()
    block["global"]["mean_gap"] = Gm.mean().round(3).to_dict()
    block["global"]["gap_by_instance"] = Gm.round(3).to_dict()
    stats_out[tag] = block

# hipotesis H1 (a las 1000 iteraciones y a las 100)
for tag in ("it100", "final"):
    b = stats_out[tag]
    wins = sum(1 for r in b["wilcoxon_cost"] if r["a"] == "AG" and r["b"] == "PSO"
               and r["p_holm"] < 0.05 and r["median_diff"] < 0)
    b["global"]["H1_instancias_AG_mejor_significativo"] = wins
    b["global"]["H1_tiempo_AG_mayor_25pct"] = bool(b["global"]["time_ratio_AG_vs_PSO_pct"] > 25)
json.dump(stats_out, open(os.path.join(RES, "stats.json"), "w"), indent=2)

# tabla LaTeX de Wilcoxon (AG vs PSO, AG-PSO vs AG) a 1000 y 100 iteraciones
def wil_table(tag, path, label, caption):
    rows = []
    for inst in INSTANCES:
        cells = [inst]
        for (a, b) in [("AG", "PSO"), ("AG-PSO", "AG"), ("AG-PSO", "PSO")]:
            # asegurar el orden de los pares definidos
            rec = [r for r in stats_out[tag]["wilcoxon_cost"] if r["instance"] == inst and
                   ((r["a"], r["b"]) == (a, b) or (r["a"], r["b"]) == (b, a))][0]
            ph = rec["p_holm"]
            ps = "<0.001" if ph < 0.001 else f"{ph:.3f}"
            sign = rec["median_diff"] if (rec["a"], rec["b"]) == (a, b) else -rec["median_diff"]
            d = rec["cliffs_delta"] if (rec["a"], rec["b"]) == (a, b) else -rec["cliffs_delta"]
            cells += [f"{sign:+.1f}", ps, f"{d:+.2f}"]
        rows.append(" & ".join(cells) + " \\\\")
    tex = ("\\begin{table}[htbp]\n\\centering\\small\n"
           f"\\caption{{{caption}}}\n\\label{{{label}}}\n"
           "\\begin{tabular}{lccc ccc ccc}\n\\toprule\n"
           " & \\multicolumn{3}{c}{AG vs. PSO} & \\multicolumn{3}{c}{AG-PSO vs. AG} & \\multicolumn{3}{c}{AG-PSO vs. PSO}\\\\\n"
           "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\n"
           "Instancia & $\\tilde{\\Delta}$ & $p_{\\text{Holm}}$ & $\\delta$ & $\\tilde{\\Delta}$ & $p_{\\text{Holm}}$ & $\\delta$ & $\\tilde{\\Delta}$ & $p_{\\text{Holm}}$ & $\\delta$ \\\\\n"
           "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"
           "\\\\[2pt]\\parbox{0.97\\linewidth}{\\footnotesize\\emph{Nota.} $\\tilde{\\Delta}$: mediana de las diferencias pareadas de costo "
           "(primer algoritmo menos segundo; negativo = el primero es mejor). $p_{\\text{Holm}}$: valor $p$ de la prueba de rangos con signo "
           "de Wilcoxon (bilateral) con corrección de Holm sobre las 18 comparaciones; $\\delta$: delta de Cliff (positivo = el primero es mejor, es decir, de menor costo). "
           f"Pares por semilla (misma población inicial), $n={n_reps}$. Elaboración propia.}}\n\\end{{table}}\n")
    open(path, "w").write(tex)

wil_table("final", os.path.join(RES, "tabla_wilcoxon_final.tex"), "tab:wil_final",
          "Pruebas pareadas de Wilcoxon sobre el costo final (500 iteraciones).")
wil_table("it100", os.path.join(RES, "tabla_wilcoxon_it100.tex"), "tab:wil_it100",
          "Pruebas pareadas de Wilcoxon sobre el costo a las 100 iteraciones.")

# ---------------------------------------------------------------- figuras
hist = {}
with open(os.path.join(RES, "history.jsonl")) as fh:
    for line in fh:
        r = json.loads(line)
        hist.setdefault((r["instance"], r["algo"]), []).append(r["hist"])

fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), sharex=False)
for ax, inst in zip(axes.ravel(), INSTANCES):
    for a in ALGOS:
        H = (np.array(hist[(inst, a)]) - OPT[inst]) / OPT[inst] * 100
        m, s = H.mean(0), H.std(0)
        x = np.arange(len(m))
        ax.plot(x, m, color=COL[a], label=LABEL[a], lw=1.6)
        ax.fill_between(x, m - s, m + s, color=COL[a], alpha=0.15)
    ax.axvline(100, color="gray", ls=":", lw=1)
    ax.set_title(f"{inst}  ($Z^*$={OPT[inst]})", fontsize=10)
    ax.set_xlabel("Iteración"); ax.set_ylabel("Brecha (%)")
    ax.grid(alpha=0.3)
axes[0, 0].legend(fontsize=8)
fig.suptitle("Convergencia: brecha media del mejor costo vs. iteración (banda = ±1 DE)", fontsize=11)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(FIG, f"convergencia.{ext}"), dpi=200)
plt.close(fig)

fig, ax = plt.subplots(figsize=(10, 4.2))
pos, ticks, labs = 0, [], []
for inst in INSTANCES:
    for k, a in enumerate(ALGOS):
        v = df[(df.instance == inst) & (df.algo == a)].gap.values
        bp = ax.boxplot(v, positions=[pos + k], widths=0.7, patch_artist=True, showfliers=True,
                        flierprops=dict(markersize=3))
        bp["boxes"][0].set(facecolor=COL[a], alpha=0.6)
        for med in bp["medians"]:
            med.set(color="black")
    ticks.append(pos + 1); labs.append(inst); pos += 4
ax.set_xticks(ticks); ax.set_xticklabels(labs)
ax.set_ylabel("Brecha final (%)"); ax.grid(axis="y", alpha=0.3)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=COL[a], alpha=0.6) for a in ALGOS],
          labels=[LABEL[a] for a in ALGOS], fontsize=8)
ax.set_title(f"Dispersión de la brecha final por instancia ({n_reps} réplicas)", fontsize=11)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(FIG, f"boxplot_gap.{ext}"), dpi=200)
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 4))
w = 0.26
T = df.groupby(["instance", "algo"]).cpu_s.agg(["mean", "std"]).reset_index()
for k, a in enumerate(ALGOS):
    t = T[T.algo == a].set_index("instance").loc[INSTANCES]
    ax.bar(np.arange(len(INSTANCES)) + (k - 1) * w, t["mean"], w, yerr=t["std"], color=COL[a],
           alpha=0.8, label=LABEL[a], capsize=2)
ax.set_xticks(range(len(INSTANCES))); ax.set_xticklabels(INSTANCES, rotation=20)
ax.set_ylabel("Tiempo de CPU (s) a 500 iteraciones"); ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(FIG, f"tiempo.{ext}"), dpi=200)
plt.close(fig)
print("Analisis listo. Reps por celda:", n_reps)

# --- post-proceso: ajusta las tablas al ancho de pagina (requiere graphicx) ---
import glob
for p in glob.glob(os.path.join(RES, "tabla_*.tex")):
    s = open(p).read()
    if "\\resizebox" not in s:
        s = s.replace("\\begin{tabular}", "\\resizebox{\\linewidth}{!}{%\n\\begin{tabular}", 1)
        s = s.replace("\\end{tabular}", "\\end{tabular}}", 1)
        open(p, "w").write(s)
