# Mediterranean Cruise Navigation Optimization — MSC Seaside

**FR** — Optimisation de la vitesse de navigation d'un paquebot (MSC Seaside, croisière réelle de 7 nuits depuis Barcelone) par programmation linéaire, avec un graphe de connaissances Neo4j et un tableau de bord Streamlit. Projet de Recherche opérationnelle.

**EN** — Speed optimization of a cruise ship (MSC Seaside, real 7-night cruise from Barcelona) with linear programming, a Neo4j knowledge graph and a Streamlit dashboard. Operations Research project.

## Question
On each leg, which speed(s) minimize fuel burned while arriving on schedule?

## Model (short)
Variables `d[l,k]` = nautical miles of leg `l` sailed at speed `v_k`.
Minimize fuel cost; constraints: distance covered (equality) and sea time ≤ available time (its dual value is the marginal price of one hour). Solved with HiGHS (simplex-type). Details in `notebooks/03_optimization.ipynb`.

## Structure
```
data/processed/      ship, ports, legs (CSV), route geometry (GeoJSON), offline coastline
optimization/model.py   the LP (same model as notebook 03)
dashboard/app.py        Streamlit dashboard
notebooks/              01 legs table · 02 load Neo4j · 03 optimization
docs/                   posters (PDF)
```

## Run locally
```
pip install -r requirements.txt
streamlit run dashboard/app.py
```

## Neo4j (optional)
By default the app reads the CSV files. To read the model inputs from Neo4j AuraDB, add `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD` to Streamlit secrets (see `secrets_example.toml`) and choose "Neo4j AuraDB graph" in the sidebar. Load the graph first with `notebooks/02_load_neo4j.ipynb`.

## Data status
Real: ship characteristics (Fincantieri), published schedule, port positions, IMO/EU rules.
Computed: sea distances (searoute 1.4.3, planning-grade).
**Estimated (documented assumptions):** fuel vs speed (propeller law), fuel price, manoeuvring time. These are *not* MSC measurements.

## Limits
One route per leg; no real weather or currents; propulsion only; fuel curve not yet calibrated on EU MRV data.
