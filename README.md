# Proyecto integrador IMAC - AG vs PSO vs AG-PSO en CVRP
Requisitos: Python >= 3.10. Corridas: solo biblioteca estandar. Analisis: numpy, scipy, pandas, matplotlib.

    python tests/test_cvrp.py          # valida Split, operadores y el optimo 784 de A-n32-k5
    python src/tune.py                 # (opcional) calibracion en A-n36-k5 y B-n44-k7 -> results/tuning.json
    python src/run_experiments.py      # 540 corridas (6 inst x 3 algoritmos x 30 semillas, 500 it, N=100) ~20-25 min
    python src/analyze.py              # tablas (results/tabla_*.tex -> tablas/), figuras (figures/), stats.json

Si relanzas en tu equipo: borra results/runs.csv y results/history.jsonl primero; results/env.json guarda tu hardware.
En LaTeX: \usepackage{booktabs,multirow,graphicx,amsmath,amssymb}; \input{tablas/tabla_final.tex};
\includegraphics[width=\linewidth]{figures/convergencia.pdf}.
Instancias: Augerat et al. (1995), CVRPLIB; distancia euclidiana redondeada (nint).
