"""
FTL Tender Copilot - v4
=============================
Merges the v2 decision engine with the v3 learned acceptance model and adds
dollar calibration from shipment cost data linked to tender history.

Inputs (OTM exports, linked by SHIPMENT_GID)
  * Tender Activity Report  : one row per tender (carrier, status, lane, pickup)
  * Shipment cost analysis  : planned carrier/cost vs actual carrier/cost, spot flag

Layers
  0. Decision-path diagnostic - for every shipment: was the planned carrier
                                tendered first, later, never; did it end in spot
  1. Data hygiene  (from v2)  - placeholder/zero rates, per-lane outliers
  2. Acceptance model (v3)    - learned, hierarchical shrinkage
                                lane+carrier -> carrier+mill -> carrier -> network
  3. Rate proxy  (NEW)        - per lane+carrier rate: OTM planned cost where the
                                carrier was planned, else median non-spot actual
  4. Sequence search (v2)     - permutation search on expected USD with a
                                calibrated cost per rejected round and a spot
                                premium that escalates per failed round
  5. Batch allocation (v2+v3) - regret-first greedy with empirical daily capacity
  6. Backtest (v3, extended)  - out-of-time: acceptance accuracy, attempts, USD

Calibrated from linked data (Jul-Nov 2026 tender window)
  * cost per extra rejected round ~ USD 109  (v2 guess: 120)
  * spot premium: ~29% if spot directly, +~5.5 pts per failed round (v2 guess: 45% + 8 pts)
Still placeholder: tender response window (hours per round) and lead time,
because the tender export has no sent/response timestamps.

Data handling: run only inside the approved IBM environment. Never commit
customer data or outputs to a public repository.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from itertools import permutations

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- config
@dataclass
class Config:
    # hygiene
    placeholder_rates: tuple = (999999.99, 99999.99, 0.0)
    max_valid_cost: float = 100_000.0
    anomaly_iqr_k: float = 1.5
    min_lane_obs_for_anomaly: int = 5
    min_rate_obs: int = 3                 # shipments behind a lane+carrier rate proxy
    rate_band: tuple = (0.6, 1.8)         # valid if within this ratio of lane median cost
    min_lane_tenders_for_change: int = 5  # evidence needed to recommend a new first carrier
    # acceptance model
    k_shrink: float = 3.0                 # chosen on out-of-time test
    p_floor: float = 0.01
    p_ceil: float = 0.99
    # dollars (calibrated; re-run calibrate() on new data)
    reject_round_cost: float = 109.0      # USD per extra rejected round
    spot_base_premium: float = 0.29       # spot vs contract when spot is used directly
    spot_escalation_per_round: float = 0.055
    # search
    max_sequence_len: int = 3
    max_candidates: int = 5
    hours_per_tender_round: float = 4.0   # [CALIBRATE] needs tender timestamps
    default_lead_time_hours: float = 48.0 # [CALIBRATE] needs order release / pickup timestamps
    # capacity
    capacity_quantile: float = 0.90
    # backtest
    train_end: str = "2026-10-01"


# --------------------------------------------------------------------------- loading
def load_tenders(path: str) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name="Sheet2", header=3, dtype=str).dropna(how="all")
    df = df[df.TENDER_TRANSACTION_NO.notna()].copy()
    df["tno"] = pd.to_numeric(df.TENDER_TRANSACTION_NO)
    df["carrier"] = df.SERVICE_PROVIDER_ID.str.replace(r"^[A-Z]+\.", "", regex=True)
    df["origin"] = df.SOURCE_LOCATION_NAME
    df["lane"] = df.origin + ">" + df.DESTINATION_CITY + "," + df.DESTINATION_LOCATION_NAME.str[-2:]
    df["pickup"] = pd.to_datetime(df.PICKUP_DATE, utc=True)
    df["accepted"] = (df.TENDER_ACCEPTANCE_STATUS == "ACCEPTED").astype(int)
    df = df.sort_values(["SHIPMENT_GID", "tno"])
    df["attempt"] = df.groupby("SHIPMENT_GID").cumcount() + 1
    return df


def load_costs(path: str) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name=1, dtype=str)
    for c in ("PLANNED_COST", "TOTAL_ACTUAL_COST"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["planned_carrier"] = df.PLANNED_SERVPROV_GID.str.replace(r"^[A-Z]+\.", "", regex=True)
    df["actual_carrier"] = df.SERVPROV_GID.str.replace(r"^[A-Z]+\.", "", regex=True)
    df["spot"] = df.COMMENT.str.startswith("Planned as")
    return df


def link(tenders: pd.DataFrame, costs: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """One row per shipment present in both exports."""
    g = tenders.groupby("SHIPMENT_GID")
    s = pd.DataFrame({
        "n_tenders": g.size(),
        "first_tendered": g.carrier.first(),
        "tendered_set": g.carrier.apply(set),
        "lane": g.lane.first(),
        "origin": g.origin.first(),
        "pickup": g.pickup.first(),
    })
    j = costs.merge(s, left_on="SHIPMENT_GID", right_index=True, how="inner")
    j["valid_cost"] = (~j.PLANNED_COST.round(2).isin(cfg.placeholder_rates) & (j.PLANNED_COST > 0)
                       & (j.TOTAL_ACTUAL_COST > 0) & (j.TOTAL_ACTUAL_COST < cfg.max_valid_cost))
    j["planned_tendered"] = [p in ts for p, ts in zip(j.planned_carrier, j.tendered_set)]
    return j


# ----------------------------------------------------------- 0. decision-path diagnostic
PATHS = {
    "A": "Planned carrier accepted on first tender",
    "B": "Planned carrier declined, contract carrier found",
    "C": "Planned carrier declined, ended in spot",
    "D": "Carrier changed before tender (planned carrier never tendered)",
    "E": "Planned carrier never tendered, ended in spot",
    "F": "Planned carrier tendered later in the sequence",
    "G": "No usable contract rate at planning (GENERIC), spot",
}


def classify_paths(j: pd.DataFrame) -> pd.Series:
    def one(r):
        if r.planned_carrier == "GENERIC":
            return "G"
        if r.planned_carrier == r.first_tendered:
            if r.n_tenders == 1 and not r.spot:
                return "A"
            return "C" if r.spot else "B"
        if not r.planned_tendered:
            return "E" if r.spot else "D"
        return "F"
    return j.apply(one, axis=1)


def path_summary(j: pd.DataFrame) -> pd.DataFrame:
    j = j.assign(path=classify_paths(j), delta=j.TOTAL_ACTUAL_COST - j.PLANNED_COST)
    v = j[j.valid_cost]
    out = j.groupby("path").size().to_frame("shipments")
    out["share_pct"] = (out.shipments / len(j) * 100).round(1)
    out["median_cost_change_pct"] = (v.assign(pct=v.delta / v.PLANNED_COST * 100)
                                     .groupby("path").pct.median()).round(1)
    out["total_cost_change_usd"] = v.groupby("path").delta.sum().round(0)
    out.insert(0, "description", out.index.map(PATHS))
    return out


# ----------------------------------------------------------- calibration from linked data
def calibrate(j: pd.DataFrame, cfg: Config) -> dict:
    v = j[j.valid_cost].copy()
    v["pct"] = v.TOTAL_ACTUAL_COST / v.PLANNED_COST - 1
    contract = v[(v.planned_carrier == v.first_tendered) & ~v.spot]
    slope_usd = np.polyfit((contract.n_tenders - 1).clip(upper=8),
                           contract.TOTAL_ACTUAL_COST - contract.PLANNED_COST, 1)[0]
    spot = v[v.spot]
    direct = spot[spot.n_tenders == 1].pct.median()
    esc = np.polyfit((spot.n_tenders - 1).clip(upper=12), spot.pct, 1)[0]
    return {"reject_round_cost": round(float(slope_usd), 1),
            "spot_base_premium": round(float(direct), 3),
            "spot_escalation_per_round": round(float(esc), 3)}


# ----------------------------------------------------------- 1. data hygiene (from v2)
def flag_rate_anomalies(rates: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """rates: lane, carrier, rate -> adds valid, issue."""
    df = rates.copy()
    df["valid"], df["issue"] = True, ""
    bad = df.rate.round(2).isin(cfg.placeholder_rates) | (df.rate <= 0)
    df.loc[bad, ["valid", "issue"]] = [False, "placeholder/zero rate"]
    for lane, g in df[df.valid].groupby("lane"):
        if len(g) < cfg.min_lane_obs_for_anomaly:
            continue
        q1, q3 = g.rate.quantile([0.25, 0.75])
        lo, hi = q1 - cfg.anomaly_iqr_k * (q3 - q1), q3 + cfg.anomaly_iqr_k * (q3 - q1)
        df.loc[g.index[(g.rate < lo) | (g.rate > hi)], "issue"] = "outlier vs lane range"
    if "lane_median" in df.columns:
        lo_r, hi_r = cfg.rate_band
        out = df.valid & ((df.rate < lo_r * df.lane_median) | (df.rate > hi_r * df.lane_median))
        df.loc[out, ["valid", "issue"]] = [False, "outside plausible band vs lane median"]
    if "obs" in df.columns:
        thin = df.valid & (df.obs < cfg.min_rate_obs)
        df.loc[thin, ["valid", "issue"]] = [False, f"fewer than {cfg.min_rate_obs} shipments"]
    return df


# ----------------------------------------------------------- 2. acceptance model (v3)
class AcceptanceModel:
    def __init__(self, cfg: Config):
        self.cfg = cfg

    def fit(self, d: pd.DataFrame) -> "AcceptanceModel":
        k = self.cfg.k_shrink
        self.g = d.accepted.mean()
        c = d.groupby("carrier").accepted.agg(["sum", "count"])
        self.p_c = (c["sum"] + k * self.g) / (c["count"] + k)
        co = d.groupby(["carrier", "origin"]).accepted.agg(["sum", "count"]).reset_index()
        co["p"] = (co["sum"] + k * co.carrier.map(self.p_c).fillna(self.g)) / (co["count"] + k)
        self.p_co = co.set_index(["carrier", "origin"]).p
        cl = d.groupby(["carrier", "lane", "origin"]).accepted.agg(["sum", "count"]).reset_index()
        prior = [self.p_co.get((a, o), self.p_c.get(a, self.g)) for a, o in zip(cl.carrier, cl.origin)]
        cl["p"] = (cl["sum"] + k * np.array(prior)) / (cl["count"] + k)
        self.p_cl = cl.set_index(["carrier", "lane"]).p
        self.n_cl = cl.set_index(["carrier", "lane"])["count"]
        return self

    def predict(self, carrier: str, lane: str, origin: str) -> tuple[float, str]:
        if (carrier, lane) in self.p_cl.index:
            p, basis = self.p_cl[(carrier, lane)], f"{int(self.n_cl[(carrier, lane)])} tenders on this lane"
        elif (carrier, origin) in self.p_co.index:
            p, basis = self.p_co[(carrier, origin)], "carrier history at this mill"
        elif carrier in self.p_c.index:
            p, basis = self.p_c[carrier], "carrier overall history"
        else:
            p, basis = self.g, "network average (no history)"
        return float(np.clip(p, self.cfg.p_floor, self.cfg.p_ceil)), basis

    def predict_frame(self, d: pd.DataFrame) -> np.ndarray:
        return np.array([self.predict(c, l, o)[0] for c, l, o in zip(d.carrier, d.lane, d.origin)])


# ----------------------------------------------------------- 3. rate proxy (NEW)
def build_rate_proxy(j: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Per lane+carrier rate. Prefer OTM planned cost (rated by OTM); fall back to
    median non-spot actual cost. Spot settlements are excluded."""
    v = j[j.valid_cost]
    planned = v.groupby(["lane", "planned_carrier"]).PLANNED_COST.agg(rate="median", obs="size").reset_index() \
        .rename(columns={"planned_carrier": "carrier"}).assign(source="OTM planned rate")
    actual = v[~v.spot].groupby(["lane", "actual_carrier"]).TOTAL_ACTUAL_COST.agg(rate="median", obs="size") \
        .reset_index().rename(columns={"actual_carrier": "carrier"}).assign(source="median contract actual")
    rates = pd.concat([planned, actual]).sort_values("obs", ascending=False) \
        .drop_duplicates(["lane", "carrier"], keep="first")
    rates = rates[rates.carrier != "GENERIC"]
    lane_med = v[~v.spot].groupby("lane").TOTAL_ACTUAL_COST.median()
    rates["lane_median"] = rates.lane.map(lane_med)
    return flag_rate_anomalies(rates.reset_index(drop=True), cfg)


# ----------------------------------------------------------- 4. sequence search (v2 engine)
def sequence_expected_cost(seq: list[tuple[float, float]], ref_rate: float, cfg: Config) -> float:
    """seq: [(rate, p_accept)]. Each rejection adds a round cost; if all decline,
    spot costs ref_rate * (1 + base + escalation * rounds tried)."""
    cost, reach = 0.0, 1.0
    for rate, p in seq:
        cost += reach * p * rate
        reach *= 1 - p
        cost += reach * cfg.reject_round_cost
    spot = ref_rate * (1 + cfg.spot_base_premium + cfg.spot_escalation_per_round * len(seq))
    return cost + reach * spot


def best_sequence(lane: str, origin: str, offers: pd.DataFrame, model: AcceptanceModel, cfg: Config,
                  lead_time_hours: float | None = None) -> dict:
    """offers: valid rows from the rate proxy for this lane (carrier, rate)."""
    cands = []
    for _, r in offers.iterrows():
        p, basis = model.predict(r.carrier, lane, origin)
        cands.append({"carrier": r.carrier, "rate": float(r.rate), "p": p, "basis": basis})
    if not cands:
        return {"sequence": [], "expected_cost": None, "spot_risk": 1.0,
                "note": "No usable contract rate on this lane: contract gap"}
    ref = float(np.median([c["rate"] for c in cands]))
    rounds = int((lead_time_hours or cfg.default_lead_time_hours) // cfg.hours_per_tender_round)
    max_len = max(1, min(cfg.max_sequence_len, rounds, len(cands)))
    cands.sort(key=lambda c: sequence_expected_cost([(c["rate"], c["p"])], ref, cfg))
    cands = cands[: cfg.max_candidates]
    best, best_cost = None, np.inf
    for L in range(1, max_len + 1):
        for perm in permutations(cands, L):
            ec = sequence_expected_cost([(c["rate"], c["p"]) for c in perm], ref, cfg)
            if ec < best_cost - 1e-9:
                best, best_cost = perm, ec
    cheapest = min(cands, key=lambda c: c["rate"])
    note = ""
    if best[0]["carrier"] != cheapest["carrier"]:
        note = (f"Lowest rate {cheapest['carrier']} (${cheapest['rate']:,.0f}) not first: "
                f"acceptance {cheapest['p']:.0%}, higher expected cost")
    return {"sequence": [{k: (round(v, 2) if isinstance(v, float) else v) for k, v in c.items()} for c in best],
            "expected_cost": round(best_cost, 2),
            "spot_risk": round(float(np.prod([1 - c["p"] for c in best])), 3),
            "note": note}


# ----------------------------------------------------------- 5. batch allocation
def empirical_capacity(tenders: pd.DataFrame, cfg: Config) -> pd.Series:
    acc = tenders[tenders.accepted == 1].assign(day=lambda x: x.pickup.dt.date)
    return acc.groupby(["carrier", "day"]).size().groupby("carrier").quantile(cfg.capacity_quantile).round()


def allocate_batch(shipments: pd.DataFrame, rates: pd.DataFrame, model: AcceptanceModel,
                   cfg: Config, capacity: pd.Series) -> pd.DataFrame:
    """Regret-first: shipments with the biggest cost gap between their best and
    second-best first carrier get their first choice first."""
    valid = rates[rates.valid]
    opts = {}
    for _, s in shipments.iterrows():
        offers = valid[valid.lane == s.lane]
        per_first = []
        for c in offers.carrier.unique():
            r = best_sequence(s.lane, s.origin, pd.concat([offers[offers.carrier == c],
                              offers[offers.carrier != c]]), model, cfg)
            if r["sequence"] and r["sequence"][0]["carrier"] == c:
                per_first.append((r["expected_cost"], c, r))
            else:  # force c first
                p, _ = model.predict(c, s.lane, s.origin)
                rate = float(offers[offers.carrier == c].rate.iloc[0])
                ec = sequence_expected_cost([(rate, p)], rate, cfg)
                per_first.append((ec, c, {"sequence": [{"carrier": c}], "expected_cost": ec}))
        opts[s.SHIPMENT_GID] = sorted(per_first, key=lambda x: x[0])
    regret = {k: (v[1][0] - v[0][0]) if len(v) > 1 else np.inf for k, v in opts.items()}
    used, rows = {}, []
    for gid in sorted(opts, key=regret.get, reverse=True):
        choice = next(((ec, c, r) for ec, c, r in opts[gid] if used.get(c, 0) < capacity.get(c, 1)), None)
        if choice is None:
            rows.append({"shipment": gid, "first_carrier": None, "expected_cost": None,
                         "note": "No capacity or contract rate"})
            continue
        ec, c, r = choice
        used[c] = used.get(c, 0) + 1
        rows.append({"shipment": gid, "first_carrier": c,
                     "sequence": " -> ".join(x["carrier"] for x in r["sequence"]),
                     "expected_cost": round(ec, 2),
                     "note": "" if c == opts[gid][0][1] else f"Moved from {opts[gid][0][1]} (capacity)"})
    return pd.DataFrame(rows)


# ----------------------------------------------------------- 6. backtest
def backtest(tenders: pd.DataFrame, linked: pd.DataFrame, cfg: Config) -> dict:
    from sklearn.metrics import roc_auc_score, brier_score_loss
    tr_t = tenders[tenders.pickup < cfg.train_end]
    te_t = tenders[tenders.pickup >= cfg.train_end].copy()
    model = AcceptanceModel(cfg).fit(tr_t)
    te_t["p"] = model.predict_frame(te_t)
    out = {"auc": round(roc_auc_score(te_t.accepted, te_t.p), 3),
           "brier": round(brier_score_loss(te_t.accepted, te_t.p), 3),
           "brier_network_avg": round(brier_score_loss(te_t.accepted, np.full(len(te_t), model.g)), 3)}

    # attempts: re-rank only carriers actually tendered (optimistic upper bound)
    att = []
    for gid, x in te_t.groupby("SHIPMENT_GID"):
        car = x.groupby("carrier").agg(p=("p", "first"), acc=("accepted", "max"))
        if car.acc.max() and len(x) > 1:
            att.append((len(x), int(np.argmax(car.sort_values("p", ascending=False).acc.values == 1)) + 1))
    a = pd.DataFrame(att, columns=["actual", "model"])
    out.update({"multi_tender_shipments": len(a), "avg_attempts_actual": round(a.actual.mean(), 2),
                "avg_attempts_model": round(a.model.mean(), 2)})

    # dollars: expected cost of model sequence vs status-quo first tender, same model + rates
    rates = build_rate_proxy(linked[linked.pickup < cfg.train_end], cfg)
    valid = rates[rates.valid]
    te = linked[(linked.pickup >= cfg.train_end) & linked.valid_cost & (linked.planned_carrier != "GENERIC")]
    rows = []
    for _, s in te.iterrows():
        offers = valid[valid.lane == s.lane]
        if len(offers) < 2 or s.first_tendered not in set(offers.carrier):
            continue
        rec = best_sequence(s.lane, s.origin, offers, model, cfg)
        cur = offers[offers.carrier == s.first_tendered]
        rest = offers[offers.carrier != s.first_tendered]
        ref = float(offers.rate.median())
        p0, _ = model.predict(s.first_tendered, s.lane, s.origin)
        tail = best_sequence(s.lane, s.origin, rest, model, cfg)
        status_quo = (p0 * float(cur.rate.iloc[0]) + (1 - p0) * (cfg.reject_round_cost +
                      (tail["expected_cost"] if tail["sequence"] else ref * (1 + cfg.spot_base_premium))))
        rows.append((rec["expected_cost"], status_quo, s.TOTAL_ACTUAL_COST,
                     rec["sequence"][0]["carrier"] != s.first_tendered))
    d = pd.DataFrame(rows, columns=["model_ec", "status_quo_ec", "actual", "changed_first"])
    out.update({
        "dollar_backtest_shipments": len(d),
        "share_first_carrier_changed": round(d.changed_first.mean(), 3),
        "expected_cost_status_quo_usd": round(d.status_quo_ec.sum()),
        "expected_cost_model_usd": round(d.model_ec.sum()),
        "estimated_reduction_pct": round((1 - d.model_ec.sum() / d.status_quo_ec.sum()) * 100, 1),
        "actual_settled_cost_usd": round(d.actual.sum()),
        "note": "Model-based estimate on a rate proxy, not a savings claim. "
                "Validate with contract rates and a controlled pilot.",
    })
    return out


def lane_recommendations(linked: pd.DataFrame, tenders: pd.DataFrame, cfg: Config,
                         min_shipments: int = 20) -> pd.DataFrame:
    model = AcceptanceModel(cfg).fit(tenders)
    rates = build_rate_proxy(linked, cfg)
    valid = rates[rates.valid]
    cur = tenders[tenders.attempt == 1].groupby("lane").carrier.agg(lambda s: s.value_counts().index[0])
    vol = linked.groupby("lane").size()
    origin = linked.groupby("lane").origin.first()
    rows = []
    for lane, n in vol[vol >= min_shipments].items():
        offers = valid[valid.lane == lane]
        if len(offers) < 2:
            continue
        rec = best_sequence(lane, origin[lane], offers, model, cfg)
        first = rec["sequence"][0]
        cur_c = cur.get(lane)
        p_cur, _ = model.predict(cur_c, lane, origin[lane]) if cur_c else (None, "")
        rows.append({"lane": lane, "shipments": int(n), "current_usual_first": cur_c,
                     "current_p_accept": round(p_cur, 2) if p_cur is not None else None,
                     "recommended_sequence": " -> ".join(x["carrier"] for x in rec["sequence"]),
                     "recommended_p_accept": first["p"], "expected_cost": rec["expected_cost"],
                     "spot_risk": rec["spot_risk"], "evidence": first["basis"], "note": rec["note"],
                     "lane_tenders_first": int(model.n_cl.get((first["carrier"], lane), 0)),
                     "change": cur_c != first["carrier"]})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["confidence"] = np.where(df.lane_tenders_first >= cfg.min_lane_tenders_for_change, "Evidence-based",
                                "Low evidence - review")
    return df.sort_values(["change", "confidence", "shipments"], ascending=[False, True, False])
    rows = []  # unreachable; kept for structure


# ----------------------------------------------------------- main
if __name__ == "__main__":
    tender_path = sys.argv[1] if len(sys.argv) > 1 else "tender_activity_report.xlsx"
    cost_path = sys.argv[2] if len(sys.argv) > 2 else "shipment_cost_analysis.xlsx"
    cfg = Config()
    tenders, costs = load_tenders(tender_path), load_costs(cost_path)
    linked = link(tenders, costs, cfg)
    print("Linked shipments:", len(linked))
    print("\nDecision paths:\n", path_summary(linked).to_string())
    print("\nCalibration from data:", calibrate(linked, cfg))
    print("\nBacktest:", backtest(tenders, linked, cfg))
    recs = lane_recommendations(linked, tenders, cfg)
    print(f"\nLanes with >=20 shipments and a rate proxy: {len(recs)}; "
          f"recommended first carrier differs on {int(recs.change.sum())}")
    with pd.ExcelWriter("v4_outputs.xlsx") as xw:
        path_summary(linked).to_excel(xw, sheet_name="Decision paths")
        recs.to_excel(xw, sheet_name="Lane recommendations", index=False)
    print("Saved v4_outputs.xlsx")
