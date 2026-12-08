"""Table of the six valency tests next to the Fig 2 values of the paper at the same beta (N = 10000, 1e7-step HOOMD runs)."""
import sys

import numpy as np

out, beta = sys.argv[1], float(sys.argv[2])
PTS = "/groups/goloborodko/projects/vladimir/EOS_project/paper/core_paper_rsc/revision_R1/tables/fig2_corrected_points.csv"
ref = {}
try:
    import pandas as pd
    P = pd.read_csv(PTS)
    for v, g in P.groupby("valency"):
        m = g[np.isclose(g.beta, beta, atol=2e-3)]
        if len(m):
            ref[int(v)] = (float(m.z.iloc[0]), m.source.iloc[0])
except Exception as e:            # pandas may be absent in the venv
    import csv
    for r in csv.DictReader(open(PTS)):
        if abs(float(r["beta"]) - beta) < 2e-3:
            ref[int(r["valency"])] = (float(r["z"]), r["source"])
print(f"\n| f | <z> OpenMM, N=100, last 15 % | sd over frames | max count | fraction above f | U/N | Fig 2 (N=10000) at beta={beta:g} |")
print("|---|---|---|---|---|---|---|")
for f in range(1, 7):
    R = np.loadtxt(f"{out}/valency_f{f}.csv", delimiter=",", skiprows=1); w = R[int(0.85 * len(R)):]
    rf = ref.get(f); rs = f"{rf[0]:.3f} ({rf[1]})" if rf else "n/a"
    print(f"| {f} | {w[:, 2].mean():.3f} | {w[:, 2].std():.3f} | {int(w[:, 3].max())} | {w[:, 4].mean():.4f} | {w[:, 5].mean():.3f} | {rs} |")
