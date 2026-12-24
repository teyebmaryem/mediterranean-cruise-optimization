"""Dashboard: speed optimization of MSC Seaside in the Mediterranean.

Run locally :  streamlit run dashboard/app.py
The app recomputes the linear program every time a control changes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.colors import sample_colorscale

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from optimization import model as M  # noqa: E402

DATA = ROOT / "data" / "processed"
NAVY, TEAL, CORAL, AMBER, GREY = "#0B2A4A", "#1B998B", "#E4572E", "#F2B134", "#9AA8B4"

st.set_page_config(page_title="MSC Seaside speed optimization", page_icon="🚢", layout="wide")

# ---------------------------------------------------------------- translations
TR = {
    "title": ("Optimiser la vitesse d'un paquebot en Méditerranée", "Optimizing a cruise ship's speed in the Mediterranean"),
    "intro": (
        "**MSC Seaside**, itinéraire réel de 7 nuits depuis Barcelone. Le navire doit arriver à l'heure à chaque escale. "
        "Naviguer plus vite que nécessaire coûte cher en carburant : ce tableau de bord calcule, par programmation linéaire, "
        "**la vitesse qui consomme le moins tout en respectant l'horaire**. Modifiez les paramètres à gauche et regardez les résultats changer.",
        "**MSC Seaside**, real 7-night itinerary from Barcelona. The ship must arrive on time at every port. "
        "Sailing faster than necessary burns a lot of fuel: this dashboard uses linear programming to compute "
        "**the speed that burns the least fuel while respecting the schedule**. Change the settings on the left and watch the results change.",
    ),
    "lang": ("Langue", "Language"),
    "controls": ("Paramètres", "Settings"),
    "source": ("Source des données du modèle", "Model data source"),
    "src_csv": ("Fichiers CSV (par défaut)", "CSV files (default)"),
    "src_neo": ("Graphe Neo4j AuraDB", "Neo4j AuraDB graph"),
    "neo_missing": ("Identifiants Neo4j introuvables dans les secrets : utilisation des fichiers CSV.", "Neo4j credentials not found in secrets: using the CSV files."),
    "neo_error": ("Connexion à Neo4j impossible ({e}). Utilisation des fichiers CSV.", "Could not connect to Neo4j ({e}). Using the CSV files."),
    "neo_ok": ("Données lues depuis Neo4j.", "Data read from Neo4j."),
    "manoeuvre": ("Temps de manœuvre par étape (h)", "Manoeuvring time per leg (h)"),
    "manoeuvre_help": ("Temps perdu pour sortir et entrer au port à faible vitesse. Hypothèse : 1 h.", "Time lost leaving and entering harbour at low speed. Assumption: 1 h."),
    "expo": ("Exposant de la loi de vitesse n", "Speed-law exponent n"),
    "expo_help": ("La puissance de propulsion varie comme vitesse^n. Théorie de l'hélice : n ≈ 3.", "Propulsion power varies as speed^n. Propeller theory: n ≈ 3."),
    "price": ("Prix du carburant ($/t)", "Fuel price ($/t)"),
    "price_help": ("Gazole marin, ordre de grandeur fin 2026 (très volatil). Il change les dollars, pas les vitesses.", "Marine gas oil, order of magnitude late 2026 (very volatile). It changes dollars, not speeds."),
    "weather": ("Scénario mauvais temps : plafonner la vitesse sur une étape", "Bad-weather scenario: cap the speed on one leg"),
    "weather_leg": ("Étape concernée", "Leg affected"),
    "weather_cap": ("Vitesse maximale autorisée (nœuds)", "Maximum allowed speed (knots)"),
    "infeasible": ("Scénario impossible : le navire ne peut pas respecter l'horaire. Étapes en cause : {m}. Augmentez le plafond de vitesse ou réduisez le temps de manœuvre.",
                   "Impossible scenario: the ship cannot meet the schedule. Legs concerned: {m}. Raise the speed cap or reduce the manoeuvring time."),
    "k_fuel": ("Carburant (propulsion), optimisé", "Fuel (propulsion), optimized"),
    "k_vs_uni": ("vs vitesse uniforme", "vs uniform speed"),
    "k_vs_21": ("vs 21 nœuds partout", "vs 21 knots everywhere"),
    "k_co2": ("CO₂ émis", "CO₂ emitted"),
    "k_co2_help": ("Dont couvert par le SEQE-UE (marché carbone) : {x} t", "Of which covered by the EU ETS (carbon market): {x} t"),
    "k_cost": ("Coût du carburant", "Fuel cost"),
    "tab1": ("Itinéraire et vitesses", "Itinerary and speeds"),
    "tab2": ("Carburant et CO₂", "Fuel and CO₂"),
    "tab3": ("Le prix du temps (dualité)", "The price of time (duality)"),
    "tab4": ("Pourquoi ça marche", "Why it works"),
    "tab5": ("Hypothèses et sources", "Assumptions and sources"),
    "map_title": ("Vitesse moyenne optimale par étape (nœuds)", "Optimal average speed per leg (knots)"),
    "leg": ("Étape", "Leg"), "route": ("Trajet", "Route"), "dist": ("Distance (nm)", "Distance (nm)"),
    "tavail": ("Temps de mer disponible (h)", "Sea time available (h)"),
    "vmin": ("Vitesse minimale requise (nds)", "Minimum speed required (kn)"),
    "vopt": ("Vitesse moyenne optimale (nds)", "Optimal average speed (kn)"),
    "mix": ("Répartition des vitesses", "Speed split"),
    "table_help": ("La vitesse minimale requise = distance ÷ temps disponible. Le modèle navigue exactement à cette vitesse moyenne : ni plus vite (coûteux), ni plus lentement (retard). Comme les niveaux de vitesse sont entiers, il combine deux vitesses voisines.",
                   "Minimum required speed = distance ÷ available time. The model sails at exactly that average speed: no faster (costly), no slower (late). Since speed levels are whole knots, it combines two neighbouring speeds."),
    "fuel_chart": ("Carburant de propulsion par étape (tonnes)", "Propulsion fuel per leg (tonnes)"),
    "s_21": ("21 nœuds partout", "21 knots everywhere"),
    "s_uni": ("Vitesse uniforme ({v} nœuds)", "Uniform speed ({v} knots)"),
    "s_opt": ("Optimisé (PL)", "Optimized (LP)"),
    "strat_help": ("**Vitesse uniforme** = une seule vitesse pour toute la croisière, celle de l'étape la plus serrée : c'est la comparaison réaliste. **21 nœuds partout** = vitesse de service puis attente au port : c'est une borne haute.",
                   "**Uniform speed** = one single speed for the whole cruise, the speed of the tightest leg: this is the realistic comparison. **21 knots everywhere** = service speed then waiting in port: this is an upper bound."),
    "strategy": ("Stratégie", "Strategy"), "fuel_t": ("Carburant (t)", "Fuel (t)"), "co2_t": ("CO₂ (t)", "CO₂ (t)"), "cost_k": ("Coût ($)", "Cost ($)"),
    "propulsion_note": ("Propulsion seule. La consommation des services du bord (hôtel, restauration) est constante pour un horaire fixé : elle ne change pas les décisions.",
                        "Propulsion only. Hotel load (cabins, restaurants) is constant over a fixed schedule: it does not change the decisions."),
    "dual_h": ("Le prix du temps : valeur duale de la contrainte d'horaire", "The price of time: dual value of the schedule constraint"),
    "dual_expl": (
        "La **valeur duale** d'une étape répond à la question : *si le navire avait une heure de plus pour cette étape, combien de dollars de carburant économiserait-il ?* "
        "Plus elle est élevée, plus l'horaire est serré (donc coûteux) sur cette étape. Elle est calculée par le solveur en même temps que la solution (cours de dualité : prix marginaux). "
        "Elle n'est exacte que pour de **petites** variations du temps.",
        "The **dual value** of a leg answers the question: *if the ship had one more hour for this leg, how many dollars of fuel would it save?* "
        "The higher it is, the tighter (and more expensive) the schedule on that leg. The solver computes it together with the solution (duality course: marginal prices). "
        "It is exact only for **small** changes of time."),
    "dual_chart": ("$ économisés par heure supplémentaire", "$ saved per extra hour"),
    "whatif": ("Testez : et si on donnait plus (ou moins) de temps à une étape ?", "Try it: what if one leg got more (or less) time?"),
    "wi_leg": ("Étape", "Leg"), "wi_hours": ("Heures ajoutées (négatif = retirées)", "Hours added (negative = removed)"),
    "wi_actual": ("Économie réelle (nouveau calcul)", "Actual saving (re-solved)"),
    "wi_pred": ("Prédiction par la valeur duale", "Prediction from the dual value"),
    "wi_note": ("Pour une toute petite variation, les deux chiffres sont identiques. Pour une variation plus grande, l'économie réelle est plus faible que la prédiction : chaque heure supplémentaire fait gagner moins que la précédente, car la courbe de consommation est convexe.",
                "For a very small change both numbers are identical. For a larger change, the real saving is smaller than the prediction: each extra hour saves less than the previous one because the fuel curve is convex."),
    "wi_infeasible": ("Avec ce temps, l'horaire devient impossible sur cette étape.", "With this time the schedule becomes impossible on this leg."),
    "curve_h": ("Pourquoi naviguer à vitesse constante et basse", "Why sail at a constant, low speed"),
    "curve_expl": (
        "Le carburant consommé **par mille** augmente comme la vitesse^(n−1) (≈ le carré de la vitesse pour n = 3). La courbe est **convexe** : "
        "aller vite sur une partie de l'étape puis lentement sur le reste coûte toujours plus que de garder la vitesse moyenne constante. "
        "La meilleure stratégie est donc d'utiliser tout le temps disponible à la vitesse la plus basse possible. Les points montrent la vitesse choisie sur chaque étape.",
        "Fuel burned **per mile** grows like speed^(n−1) (≈ the square of speed for n = 3). The curve is **convex**: "
        "sailing fast on part of a leg and slowly on the rest always costs more than keeping the average speed constant. "
        "The best strategy is therefore to use all available time at the lowest possible speed. The dots show the speed chosen on each leg."),
    "curve_x": ("Vitesse (nœuds)", "Speed (knots)"), "curve_y": ("Carburant par mille marin (t/nm)", "Fuel per nautical mile (t/nm)"),
    "about_real": ("Données réelles ou calculées", "Real or computed data"),
    "about_real_t": (
        "- Caractéristiques du navire : fiche technique du constructeur Fincantieri (323 m, 21 nœuds de service, 2 × 20 MW de propulsion).\n"
        "- Horaires d'escale : horaires publiés de la croisière MSC Seaside de 7 nuits depuis Barcelone (été).\n"
        "- Positions des ports : base de ports UN/LOCODE fournie avec la bibliothèque *searoute*.\n"
        "- Distances : calculées par plus court chemin (Dijkstra) sur le réseau maritime Eurostat, via *searoute* (précision de planification, pas de navigation).\n"
        "- Règles : zone SECA Méditerranée (soufre ≤ 0,10 % depuis le 1er mai 2025) et marché carbone UE (SEQE-UE, 100 % des émissions entre ports UE, 50 % si un port est hors UE).",
        "- Ship characteristics: Fincantieri (builder) technical sheet (323 m, 21 knots service speed, 2 × 20 MW propulsion).\n"
        "- Port schedule: published times of the 7-night MSC Seaside cruise from Barcelona (summer).\n"
        "- Port positions: UN/LOCODE port dataset shipped with the *searoute* library.\n"
        "- Distances: shortest paths (Dijkstra) on the Eurostat maritime network, through *searoute* (planning accuracy, not for navigation).\n"
        "- Rules: Mediterranean SECA (sulphur ≤ 0.10 % since 1 May 2025) and the EU carbon market (EU ETS, 100 % of emissions between EU ports, 50 % if one port is outside the EU)."),
    "about_est": ("Estimations documentées", "Documented estimates"),
    "about_est_t": (
        "- **Consommation en fonction de la vitesse** : loi d'hélice (puissance ∝ vitesse^n), avec 75 % de la puissance de propulsion à 21 nœuds et 0,195 kg de carburant par kWh. Ce sont des hypothèses, pas des mesures de MSC.\n"
        "- **Prix du carburant** : ordre de grandeur du gazole marin fin 2026.\n"
        "- **Temps de manœuvre** : 1 h par étape.\n"
        "- **Facteur CO₂** : facteur de conversion OMI du gazole marin (3,206 t de CO₂ par tonne de carburant).\n\n"
        "Les **vitesses optimales** et les **pourcentages d'économie** ne dépendent pas des constantes de calibrage (puissance de référence, consommation spécifique, prix). Seuls les tonnes et les dollars en dépendent.",
        "- **Fuel vs speed**: propeller law (power ∝ speed^n), with 75 % of propulsion power at 21 knots and 0.195 kg of fuel per kWh. These are assumptions, not MSC measurements.\n"
        "- **Fuel price**: order of magnitude of marine gas oil in late 2026.\n"
        "- **Manoeuvring time**: 1 h per leg.\n"
        "- **CO₂ factor**: IMO conversion factor for marine gas oil (3.206 t of CO₂ per tonne of fuel).\n\n"
        "The **optimal speeds** and the **percentage savings** do not depend on the calibration constants (reference power, specific consumption, price). Only tonnes and dollars do."),
    "about_lim": ("Limites", "Limits"),
    "about_lim_t": (
        "- Un seul itinéraire par étape ; pas de météo réelle ni de courants (le scénario de mauvais temps est un simple plafond de vitesse).\n"
        "- Le modèle ne contient que la propulsion.\n"
        "- À étalonner avec les consommations annuelles réelles du navire (base EU MRV).",
        "- One route per leg; no real weather or currents (the bad-weather scenario is a simple speed cap).\n"
        "- The model covers propulsion only.\n"
        "- To be calibrated with the ship's real annual consumption (EU MRV database)."),
    "about_model": ("Le modèle", "The model"),
    "about_arch": ("**Architecture** : Neo4j stocke et relie les informations (navire, ports, étapes, règlements) ; Python et le solveur (HiGHS) calculent ; ce tableau de bord affiche.",
                   "**Architecture**: Neo4j stores and links the information (ship, ports, legs, regulations); Python and the solver (HiGHS) compute; this dashboard displays."),
}


def tt(key, **kw):
    s = TR[key][0 if LANG == "fr" else 1]
    return s.format(**kw) if kw else s


def num(x, d=0):
    s = f"{x:,.{d}f}"
    return s.replace(",", "\u202f").replace(".", ",") if LANG == "fr" else s


PORT_NAMES = {"Napoli": ("Naples", "Naples"), "Livorno": ("Livourne", "Livorno"), "Barcelona": ("Barcelone", "Barcelona"), "Palermo": ("Palerme", "Palermo")}


def pname(n):
    return PORT_NAMES.get(n, (n, n))[0 if LANG == "fr" else 1]


# ---------------------------------------------------------------- data
@st.cache_data
def load_csv_inputs():
    legs = pd.read_csv(DATA / "legs_v0.csv")
    ports = pd.read_csv(DATA / "ports.csv")
    names = ports.set_index("port_id")["name"]
    legs["origin"] = legs.origin.map(names)
    legs["destination"] = legs.destination.map(names)
    return legs[["leg_id", "order", "origin", "destination", "D_nm", "window_h", "ets_share"]]


QUERY_B = """
MATCH (l:Leg)<-[r:APPLIES_TO]-(:Regulation {regulation_id: "EU_ETS_MARITIME"}),
      (l)-[:DEPARTS_FROM]->(o:Port), (l)-[:ARRIVES_AT]->(d:Port)
RETURN l.leg_id AS leg_id, l.order AS order, o.name AS origin, d.name AS destination,
       l.distance_nm AS D_nm, l.window_h AS window_h, r.share AS ets_share
ORDER BY l.order
"""


@st.cache_data(ttl=600, show_spinner="Neo4j ...")
def load_neo4j_inputs(uri, user, pwd):
    from neo4j import GraphDatabase
    drv = GraphDatabase.driver(uri, auth=(user, pwd))
    try:
        with drv.session() as s:
            df = pd.DataFrame([r.data() for r in s.run(QUERY_B)])
    finally:
        drv.close()
    if df.empty:
        raise ValueError("empty result")
    return df


@st.cache_data
def load_geo():
    ports = pd.read_csv(DATA / "ports.csv")
    routes = json.load(open(DATA / "routes_v0.geojson"))
    coast = json.load(open(DATA / "coastline_med.json"))
    return ports, routes, coast


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    LANG = "fr" if st.radio("Langue / Language", ["Français", "English"], horizontal=True) == "Français" else "en"
    st.header(tt("controls"))

    source = st.radio(tt("source"), [tt("src_csv"), tt("src_neo")])
    manoeuvre = st.slider(tt("manoeuvre"), 0.0, 2.0, 1.0, 0.25, help=tt("manoeuvre_help"))
    n_exp = st.slider(tt("expo"), 2.5, 3.5, 3.0, 0.1, help=tt("expo_help"))
    price = st.slider(tt("price"), 800, 2500, 1500, 50, help=tt("price_help"))

    legs = load_csv_inputs()
    if source == tt("src_neo"):
        try:
            sec = st.secrets
            legs_n = load_neo4j_inputs(sec["NEO4J_URI"], sec.get("NEO4J_USERNAME", "neo4j"), sec["NEO4J_PASSWORD"])
            legs = legs_n[["leg_id", "order", "origin", "destination", "D_nm", "window_h", "ets_share"]]
            st.success(tt("neo_ok"))
        except (KeyError, FileNotFoundError):
            st.warning(tt("neo_missing"))
        except Exception as e:  # connection, authentication, empty result ...
            st.warning(tt("neo_error", e=str(e)[:80]))

    st.divider()
    caps = {}
    if st.checkbox(tt("weather")):
        wl = st.selectbox(tt("weather_leg"), list(legs.leg_id),
                          format_func=lambda i: f"{i}  {pname(legs.set_index('leg_id').origin[i])} → {pname(legs.set_index('leg_id').destination[i])}")
        wc = st.slider(tt("weather_cap"), 10.0, 22.0, 16.0, 0.5)
        caps[wl] = wc

# ---------------------------------------------------------------- solve
ports, routes, coast = load_geo()
res = M.solve(legs, manoeuvre_h=manoeuvre, n=n_exp, price=float(price), caps=caps)

st.title(tt("title"))
st.markdown(tt("intro"))

if not res.feasible:
    st.error(tt("infeasible", m=res.message))
    st.stop()

T_ = res.totals
out = res.legs.copy()
out["label"] = out.apply(lambda r: f"{r.leg_id}  {pname(r.origin)} → {pname(r.destination)}", axis=1)

# ---------------------------------------------------------------- KPIs
c1, c2, c3, c4 = st.columns(4)
c1.metric(tt("k_fuel"), f"{num(T_['fuel_opt'])} t", f"−{num(T_['saving_vs_uniform_pct'])} % {tt('k_vs_uni')}", delta_color="inverse")
c2.metric(tt("k_vs_21"), f"−{num(T_['saving_vs_21_pct'])} %", f"{num(T_['fuel_21'])} t → {num(T_['fuel_opt'])} t", delta_color="off")
c3.metric(tt("k_co2"), f"{num(T_['co2_opt'])} t", help=tt("k_co2_help", x=num(T_["co2_ets"])))
c4.metric(tt("k_cost"), f"${num(res.cost_usd / 1000)} k", help=tt("price_help"))

tabs = st.tabs([tt("tab1"), tt("tab2"), tt("tab3"), tt("tab4"), tt("tab5")])


# ---------------------------------------------------------------- map helper
def build_map():
    fig = go.Figure()
    for p in coast["polygons"]:
        fig.add_trace(go.Scatter(x=p["x"], y=p["y"], mode="lines", fill="toself", fillcolor="#F4F1EA",
                                 line=dict(color="#8A9BA8", width=0.6), hoverinfo="skip", showlegend=False))
    vmin, vmax = 9.0, 22.0
    speed = dict(zip(out.leg_id, out.avg_speed_kn))
    mixmap = dict(zip(out.leg_id, out.speed_mix))
    dmap = dict(zip(out.leg_id, out.D_nm))
    for ft in routes["features"]:
        lid = ft["properties"]["leg_id"]
        xs, ys = zip(*ft["geometry"]["coordinates"])
        color = sample_colorscale("YlOrRd", [(speed[lid] - vmin) / (vmax - vmin)])[0]
        txt = f"<b>{lid}</b><br>{num(dmap[lid])} nm<br>{num(speed[lid], 1)} kn<br>{mixmap[lid]}"
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=color, width=6), text=[txt] * len(xs),
                                 hoverinfo="text", showlegend=False))
        mid = len(xs) // 2
        fig.add_annotation(x=xs[mid], y=ys[mid], text=f"<b>{lid}</b>", showarrow=False, font=dict(size=13, color=NAVY),
                           bgcolor="rgba(255,255,255,0.85)", borderpad=2)
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", showlegend=False, hoverinfo="skip",
                             marker=dict(colorscale="YlOrRd", cmin=vmin, cmax=vmax, color=[vmin], showscale=True,
                                         colorbar=dict(title=dict(text="kn"), len=0.7, thickness=14))))
    pp = ports.copy()
    pp["lab"] = pp["name"].map(pname)
    fig.add_trace(go.Scatter(x=pp.lon, y=pp.lat, mode="markers+text", text=pp.lab, textposition="top center",
                             textfont=dict(size=13, color=NAVY), marker=dict(size=11, color=NAVY, line=dict(color="white", width=1.5)),
                             hoverinfo="text", showlegend=False))
    fig.update_layout(height=560, margin=dict(l=0, r=0, t=0, b=0), plot_bgcolor="#DCEBF5", paper_bgcolor="white",
                      xaxis=dict(range=[-4.2, 18.0], visible=False, constrain="domain"),
                      yaxis=dict(range=[34.6, 44.9], visible=False, scaleanchor="x", scaleratio=1.3))
    return fig


# ---------------------------------------------------------------- tab 1
with tabs[0]:
    st.subheader(tt("map_title"))
    st.plotly_chart(build_map(), width="stretch")
    tab = out[["label", "D_nm", "T_h", "v_min_kn", "avg_speed_kn", "speed_mix"]].rename(columns={
        "label": tt("leg"), "D_nm": tt("dist"), "T_h": tt("tavail"), "v_min_kn": tt("vmin"), "avg_speed_kn": tt("vopt"), "speed_mix": tt("mix")})
    st.dataframe(tab, hide_index=True, width="stretch",
                 column_config={tt("dist"): st.column_config.NumberColumn(format="%.0f"),
                                tt("tavail"): st.column_config.NumberColumn(format="%.1f"),
                                tt("vmin"): st.column_config.NumberColumn(format="%.1f"),
                                tt("vopt"): st.column_config.NumberColumn(format="%.1f")})
    st.caption(tt("table_help"))

# ---------------------------------------------------------------- tab 2
with tabs[1]:
    st.subheader(tt("fuel_chart"))
    s_uni = tt("s_uni", v=num(T_["v_uni"], 1))
    fig = go.Figure()
    fig.add_bar(x=out.leg_id, y=out.fuel_21kn_t, name=tt("s_21"), marker_color=GREY)
    fig.add_bar(x=out.leg_id, y=out.fuel_uniform_t, name=s_uni, marker_color=AMBER)
    fig.add_bar(x=out.leg_id, y=out.fuel_opt_t, name=tt("s_opt"), marker_color=TEAL)
    fig.update_layout(barmode="group", template="plotly_white", height=420, margin=dict(t=10),
                      yaxis_title="t", legend=dict(orientation="h", y=-0.15))
    st.plotly_chart(fig, width="stretch")
    st.markdown(tt("strat_help"))
    summ = pd.DataFrame({
        tt("strategy"): [tt("s_21"), s_uni, tt("s_opt")],
        tt("fuel_t"): [T_["fuel_21"], T_["fuel_uni"], T_["fuel_opt"]],
        tt("co2_t"): [T_["co2_21"], T_["co2_uni"], T_["co2_opt"]],
        tt("cost_k"): [T_["fuel_21"] * price, T_["fuel_uni"] * price, T_["fuel_opt"] * price],
    })
    st.dataframe(summ, hide_index=True, width="stretch",
                 column_config={tt("fuel_t"): st.column_config.NumberColumn(format="%.0f"), tt("co2_t"): st.column_config.NumberColumn(format="%.0f"),
                                tt("cost_k"): st.column_config.NumberColumn(format="$%.0f")})
    st.caption(tt("propulsion_note"))

# ---------------------------------------------------------------- tab 3
with tabs[2]:
    st.subheader(tt("dual_h"))
    st.info(tt("dual_expl"))
    fig = go.Figure(go.Bar(x=out.label, y=out.dual_usd_per_h, marker_color=CORAL, text=[f"${num(v)}" for v in out.dual_usd_per_h], textposition="outside"))
    fig.update_layout(template="plotly_white", height=380, yaxis_title=tt("dual_chart"), margin=dict(t=20),
                      yaxis_range=[0, float(out.dual_usd_per_h.max()) * 1.2])
    st.plotly_chart(fig, width="stretch")

    st.subheader(tt("whatif"))
    w1, w2 = st.columns(2)
    wi_leg = w1.selectbox(tt("wi_leg"), list(out.leg_id), index=4, format_func=lambda i: out.set_index("leg_id").label[i])
    wi_h = w2.slider(tt("wi_hours"), -2.0, 3.0, 1.0, 0.25)
    res2 = M.solve(legs, manoeuvre_h=manoeuvre, n=n_exp, price=float(price), caps=caps, extra_hours={wi_leg: wi_h})
    if res2.feasible:
        actual = res.cost_usd - res2.cost_usd
        pred = float(out.set_index("leg_id").dual_usd_per_h[wi_leg]) * wi_h
        a, b = st.columns(2)
        a.metric(tt("wi_actual"), f"${num(actual)}")
        b.metric(tt("wi_pred"), f"${num(pred)}")
        st.caption(tt("wi_note"))
    else:
        st.warning(tt("wi_infeasible"))

# ---------------------------------------------------------------- tab 4
with tabs[3]:
    st.subheader(tt("curve_h"))
    st.markdown(tt("curve_expl"))
    vs = np.linspace(10, 22, 100)
    fig = go.Figure()
    fig.add_scatter(x=vs, y=M.fuel_per_nm(vs, n=n_exp), mode="lines", line=dict(color=NAVY, width=3), name="f(v)")
    fig.add_scatter(x=out.avg_speed_kn, y=M.fuel_per_nm(out.avg_speed_kn.to_numpy(), n=n_exp), mode="markers+text", text=out.leg_id,
                    textposition="top center", marker=dict(size=13, color=TEAL), name=tt("s_opt"))
    fig.add_vline(x=M.V_SERVICE, line_dash="dash", line_color=GREY, annotation_text="21 kn")
    fig.update_layout(template="plotly_white", height=420, xaxis_title=tt("curve_x"), yaxis_title=tt("curve_y"), margin=dict(t=20), showlegend=False)
    st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- tab 5
with tabs[4]:
    st.markdown(tt("about_arch"))
    st.subheader(tt("about_real"))
    st.markdown(tt("about_real_t"))
    st.subheader(tt("about_est"))
    st.markdown(tt("about_est_t"))
    st.subheader(tt("about_lim"))
    st.markdown(tt("about_lim_t"))
    st.subheader(tt("about_model"))
    st.latex(r"\min Z=\sum_{\ell}\sum_{k}p\,f_k\,d_{\ell k}\quad \text{s.t.}\quad \sum_k d_{\ell k}=D_\ell,\quad \sum_k \frac{d_{\ell k}}{v_k}\le T_\ell,\quad d_{\ell k}\ge 0")
