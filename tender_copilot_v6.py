"""
AI Tender - FTL Tender Copilot v6 (working prototype)
==================================================
Question it answers: for each TL shipment, in what order should carriers be
tendered to minimize expected total cost, given that carriers reject and that
Spot gets more expensive the longer we wait?

What changed from v5 (each change was tested on Jul-Nov 2026 data)
  1. Clean acceptance labels. A Spot award is confirmed in OTM by an ordinary
     tender to the winner. Those confirmations (about 10% of all acceptances)
     are not contract acceptances and are now removed before learning.
  2. Online acceptance model. Shrinkage estimates update with every new tender
     (as production would, daily) instead of being frozen at training time.
  3. No double-counted rejection cost. On contract outcomes, carriers are paid
     their own contract rate; the extra cost after a rejection is fully explained
     by the next carrier's rate, which the sequence already prices. The real
     cost of delay is the Spot premium, which rises per failed contract tender.
     "Go to Spot now" is evaluated as an option.
  4. Rates priced as of the pickup date (not latest in window), with per-mile vs
     flat basis, MIN_COST floor, state-zone fallback, and a weekly per-mile fuel
     table that is the same for all carriers.
  5. Cold-start guardrail: carriers with little lane history are ranked on a
     pessimistic estimate (lower quantile of the posterior); "pilot" mode only
     allows an evidence-backed first carrier.
  6. Carriers missing from the rate export (or rated at $0, e.g. dedicated
     fleets) get a clearly labelled proxy cost instead of being silently dropped.
  7. Honest evaluation: savings reported as a range under three policies, plus a
     check of the cost model against what was actually paid.
  8. Loaders ready for the two missing data sets (carrier change history,
     tender timestamps).

Inputs (OTM exports)
  * Tender Activity Report        (Sheet2, header row 4)
  * Shipment cost analysis        (second sheet)
  * TL Rate Export                (header row 2)
  * Audit Report                  (header row 2) - distance, fuel per mile
  * Optional later: change history, tender timestamps (see bottom)

Guardrails
  * Model-based estimates are never measured savings.
  * Every recommendation states its evidence ("12 of 14 accepted on this lane").
  * Designed business rules (asset preference, commitments, insurance blocking)
    are flagged, not optimized away.
  * Run only inside the approved environment. Never publish client data or outputs.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from itertools import permutations

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist


# =============================================================================
# Configuration
# =============================================================================
@dataclass
class Config:
    # acceptance model
    k_shrink: float = 3.0              # prior strength (tested 3 / 10 / 25 out of time)
    min_lane_evidence: int = 5         # clean lane tenders needed to trust a lane estimate
    lcb_quantile: float = 0.25         # pessimistic quantile used below min_lane_evidence
    p_floor: float = 0.01
    p_ceil: float = 0.99
    # cost model (re-estimated by calibrate_spot_curve)
    spot_base: float = 0.158           # Spot premium vs lane median contract, no failed tenders
    spot_per_failed: float = 0.060     # extra premium per failed contract tender
    admin_cost_per_tender: float = 0.0 # [CALIBRATE] planner time per tender, unknown today
    # acceptance multiplier by round (round 1, 2, 3, 4+), re-estimated by calibrate_rounds:
    # the same carrier accepts less when asked after others declined (harder load, less time)
    round_factors: tuple = (1.07, 0.83, 0.78, 0.55)
    fuel_per_mile_default: float = 0.96
    # search
    max_rounds: int = 3                # [CALIBRATE] needs tender timestamps and lead time
    max_candidates: int = 6
    pilot_min_gain: float = 0.02       # pilot changes a lane's first carrier only if >= 2% better
    pilot_min_first_acceptance: float = 0.5   # delay/service risk is unpriced until timestamps exist
    spot_now_margin: float = 0.05      # recommend Spot now only if clearly cheaper (Spot prices are uncertain)
    # proxies for carriers without a usable contract rate
    proxy_min_obs: int = 3
    # backtest
    train_end: str = "2026-10-01"
    # carriers treated as business-rule carriers (e.g. dedicated); filled from data
    rule_carriers: set = field(default_factory=set)


# =============================================================================
# Loading
# =============================================================================
def load_costs(path: str) -> pd.DataFrame:
    c = pd.read_excel(path, sheet_name=1, dtype=str)
    for k in ("PLANNED_COST", "TOTAL_ACTUAL_COST"):
        c[k] = pd.to_numeric(c[k], errors="coerce")
    c["planned"] = c.PLANNED_SERVPROV_GID.str.replace(r"^[^.]+\.", "", regex=True)
    c["actual"] = c.SERVPROV_GID.str.replace(r"^[^.]+\.", "", regex=True)
    c["spot"] = c.COMMENT.str.startswith("Planned as").fillna(False).astype(bool)
    return c


def load_tenders(path: str, costs: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per tender. Flags Spot-award confirmations so they can be excluded."""
    t = pd.read_excel(path, sheet_name="Sheet2", header=3, dtype=str).dropna(how="all")
    t = t[t.TENDER_TRANSACTION_NO.notna()].copy()
    t["tno"] = pd.to_numeric(t.TENDER_TRANSACTION_NO)
    t["carrier"] = t.SERVICE_PROVIDER_ID.str.replace(r"^[^.]+\.", "", regex=True)
    t["origin"] = t.SOURCE_LOCATION_NAME
    t["ocity"] = t.SOURCE_CITY.str.strip()
    t["dcity"] = t.DESTINATION_CITY.str.strip()
    t["dst"] = t.DESTINATION_LOCATION_NAME.str[-2:]
    t["lane"] = t.origin + ">" + t.dcity + "," + t.dst
    t["pick"] = pd.to_datetime(t.PICKUP_DATE, utc=True).dt.tz_localize(None)
    t["y"] = (t.TENDER_ACCEPTANCE_STATUS == "ACCEPTED").astype(int)
    t = t.sort_values("tno").reset_index(drop=True)
    t["spot_confirm"] = False
    if costs is not None:
        sp = costs[costs.spot].set_index("SHIPMENT_GID").actual
        is_sp = t.SHIPMENT_GID.isin(sp.index) & (t.y == 1)
        t.loc[is_sp, "spot_confirm"] = (t.loc[is_sp, "carrier"].values
                                        == t.loc[is_sp, "SHIPMENT_GID"].map(sp).values)
    return t


def load_rates(path: str) -> pd.DataFrame:
    r = pd.read_excel(path, header=1, dtype=str).dropna(subset=["SCAC"])
    r["cost"] = pd.to_numeric(r.COST, errors="coerce")
    r["min_cost"] = pd.to_numeric(r.MIN_COST, errors="coerce").fillna(0)
    r["eff"] = pd.to_datetime(r.EFFECTIVE_DATE, errors="coerce")
    exp = r.EXPIRATION_DATE.fillna("2262-01-01")
    exp = exp.where(exp.str[:4] < "2262", "2262-01-01")          # 2999 overflows pandas
    r["exp"] = pd.to_datetime(exp, errors="coerce").fillna(pd.Timestamp("2262-01-01"))
    for a, b in (("ocity", "ORIGIN_CITY"), ("ost", "ORIGIN_STATE"),
                 ("dcity", "DESTINATION_CITY"), ("dst", "DESTINATION_STATE")):
        r[a] = r[b].str.strip()
    r["zone"] = r.dcity.isin(["-", ""])
    # Basis rule validated against OTM's applied basis in the audit report:
    # non-zero <$20 = per mile, >=$100 = flat; $0 rows are not prices (dedicated).
    r["basis"] = np.select([r.cost <= 0, r.cost < 20, r.cost >= 100],
                           ["zero", "per_mile", "flat"], "ambiguous")
    return r


def load_audit(path: str) -> pd.DataFrame:
    a = pd.read_excel(path, header=1, dtype=str).dropna(subset=["SHIPMENT_XID"])
    a = a[a.MODE == "TL"].copy()
    a["dist"] = pd.to_numeric(a.TOTAL_DISTANCE, errors="coerce")
    a["fuel_pm"] = a.FUEL_DETAIL.str.extract(r"([\d\.]+) USD per 1 MI")[0].astype(float)
    a["ship"] = pd.to_datetime(a.ACTUAL_SHIP_DATE, errors="coerce")
    a["ocity"] = a.SOURCE_CITY.str.strip()
    a["dcity"] = a.DESTINATION_CITY.str.strip()
    a["dst"] = a.DESTINATION_PROVINCE_CODE.str.strip()
    return a


# =============================================================================
# Lane geometry and fuel
# =============================================================================
def origin_states(t: pd.DataFrame, r: pd.DataFrame, a: pd.DataFrame) -> pd.Series:
    st = r.groupby("ocity").ost.agg(lambda s: s.value_counts().index[0])
    st2 = a.groupby("ocity").SOURCE_PROVINCE_CODE.first()
    oc = t.groupby("origin").ocity.first()
    return oc.map(st).fillna(oc.map(st2))


def fuel_table(a: pd.DataFrame) -> pd.Series:
    """Weekly fuel $/mile (same for all carriers). Falls back to default outside range."""
    x = a.dropna(subset=["fuel_pm"])
    return x.groupby(x.ship.dt.to_period("W")).fuel_pm.median()


def fuel_for(dates: pd.Series, ft: pd.Series, cfg: Config) -> np.ndarray:
    wk = dates.dt.to_period("W")
    return wk.map(ft).astype(float).fillna(cfg.fuel_per_mile_default).values


# =============================================================================
# Contract rates as of the pickup date
# =============================================================================
def asof_offers(q: pd.DataFrame, r: pd.DataFrame) -> pd.DataFrame:
    """q: rows with SCAC, ocity, ost, dcity, dst, pick (+ any ids).
    Returns q with cost/min_cost/basis/zone_used from the rate effective at pickup:
    exact destination city first, then state zone."""
    q = q.reset_index(drop=True).copy()
    q["_rid"] = np.arange(len(q))
    r = r[r.basis.isin(["per_mile", "flat"])]
    found = []
    for zone in (False, True):
        rr = r[r.zone == zone].copy()
        rr["k"] = rr.SCAC + "|" + rr.ocity + "|" + rr.ost + "|" + (rr.dcity if not zone else "-") + "|" + rr.dst
        qq = q.copy()
        qq["k"] = (qq.SCAC + "|" + qq.ocity.fillna("") + "|" + qq.ost.fillna("") + "|"
                   + (qq.dcity if not zone else "-") + "|" + qq.dst)
        m = pd.merge_asof(qq.sort_values("pick"),
                          rr[["k", "eff", "exp", "cost", "min_cost", "basis"]].sort_values("eff"),
                          left_on="pick", right_on="eff", by="k", direction="backward")
        m = m[m.cost.notna() & (m.exp >= m.pick)].assign(zone_used=zone)
        found.append(m[["_rid", "cost", "min_cost", "basis", "zone_used"]])
    z = pd.concat(found).sort_values(["_rid", "zone_used"]).drop_duplicates("_rid")
    return q.merge(z, on="_rid", how="left").drop(columns="_rid")


def base_cost(df: pd.DataFrame, dist: np.ndarray) -> np.ndarray:
    b = np.where(df.basis == "flat", np.maximum(df.cost, df.min_cost),
                 np.maximum(df.cost * dist, df.min_cost))
    return np.where(df.basis.isna(), np.nan, b)


# =============================================================================
# Shipment table and lane distance
# =============================================================================
def build_shipments(t_clean, t_raw, costs, r, a, ost, cfg) -> pd.DataFrame:
    """One row per TL shipment (including direct-to-Spot loads with no clean tender)."""
    g = t_raw.groupby("SHIPMENT_GID")
    s = pd.DataFrame({"origin": g.origin.first(), "ocity": g.ocity.first(), "dcity": g.dcity.first(),
                      "dst": g.dst.first(), "lane": g.lane.first(), "pick": g.pick.first()}).reset_index()
    gc = t_clean.groupby("SHIPMENT_GID")
    s["n_contract_tenders"] = s.SHIPMENT_GID.map(gc.size()).fillna(0).astype(int)
    s["first_tendered"] = s.SHIPMENT_GID.map(gc.carrier.first())
    s["contract_accepted"] = s.SHIPMENT_GID.map(gc.y.max()).fillna(0).astype(int)
    s["ost"] = s.origin.map(ost)
    s = s.merge(costs[["SHIPMENT_GID", "planned", "actual", "PLANNED_COST", "TOTAL_ACTUAL_COST", "spot"]],
                on="SHIPMENT_GID", how="left")
    s["spot"] = s.spot.fillna(False).astype(bool)
    s["valid_cost"] = (s.TOTAL_ACTUAL_COST > 0) & (s.TOTAL_ACTUAL_COST < 20_000)
    # distance: measured (audit) first, else implied from the planned carrier's per-mile rate
    ad = a[(a.dist > 0) & (a.dist < 2500)].groupby(["ocity", "dcity", "dst"]).dist.median()
    s["dist_measured"] = [ad.get(k, np.nan) for k in zip(s.ocity, s.dcity, s.dst)]
    pr = asof_offers(s[["ocity", "ost", "dcity", "dst", "pick"]].assign(SCAC=s.planned.fillna("")), r)
    ok = (pr.basis == "per_mile").values & (s.PLANNED_COST > 0).values & (s.PLANNED_COST < 20_000).values
    s["dist_implied"] = np.where(ok, s.PLANNED_COST / (pr.cost.values + cfg.fuel_per_mile_default), np.nan)
    dm = s.groupby("lane").dist_measured.median()
    di = s.groupby("lane").dist_implied.median()
    s["dist"] = s.lane.map(dm).fillna(s.lane.map(di))
    s["dist_source"] = np.where(s.lane.map(dm).notna(), "measured",
                                np.where(s.dist.notna(), "implied", "none"))
    return s


# =============================================================================
# Acceptance model (online hierarchical shrinkage)
# =============================================================================
class AcceptanceModel:
    """Hierarchy: lane+carrier -> carrier+mill -> carrier -> network.
    fit() on clean tenders; in production, refit daily on all clean tenders to date."""

    def __init__(self, cfg: Config):
        self.cfg = cfg

    def fit(self, d: pd.DataFrame) -> "AcceptanceModel":
        k = self.cfg.k_shrink
        self.g = (d.y.sum() + 1) / (len(d) + 2)
        c = d.groupby("carrier").y.agg(["sum", "count"])
        self.p_c = (c["sum"] + k * self.g) / (c["count"] + k)
        co = d.groupby(["carrier", "origin"]).y.agg(["sum", "count"])
        pri = co.index.get_level_values(0).map(self.p_c).fillna(self.g).values
        self.p_co = (co["sum"] + k * pri) / (co["count"] + k)
        cl = d.groupby(["carrier", "lane", "origin"]).y.agg(["sum", "count"]).reset_index()
        cl["prior"] = [self.p_co.get((c_, o_), self.p_c.get(c_, self.g)) for c_, o_ in zip(cl.carrier, cl.origin)]
        self.cl = cl.drop_duplicates(["carrier", "lane"]).set_index(["carrier", "lane"])
        self._cache = {}
        return self

    def estimate(self, carrier: str, lane: str, origin: str) -> dict:
        key = (carrier, lane, origin)
        if key in self._cache:
            return self._cache[key]
        k, cfg = self.cfg.k_shrink, self.cfg
        prior = self.p_co.get((carrier, origin), self.p_c.get(carrier, self.g))
        if (carrier, lane) in self.cl.index:
            row = self.cl.loc[(carrier, lane)]
            n, s_, prior = int(row["count"]), int(row["sum"]), float(row["prior"])
        else:
            n, s_ = 0, 0
        a_, b_ = s_ + k * prior, (n - s_) + k * (1 - prior)
        p_mean = a_ / (a_ + b_)
        p_rank = p_mean if n >= cfg.min_lane_evidence else beta_dist.ppf(cfg.lcb_quantile, a_, b_)
        if n >= cfg.min_lane_evidence:
            basis = f"{s_} of {n} accepted on this lane"
        elif n > 0:
            basis = f"only {n} tender(s) on this lane ({s_} accepted); cautious estimate"
        elif carrier in self.p_c.index:
            basis = f"no history on this lane (carrier overall {self.p_c[carrier]:.0%}); cautious estimate"
        else:
            basis = "no history; network average, cautious estimate"
        clip = lambda x: float(np.clip(x, cfg.p_floor, cfg.p_ceil))
        out = {"p_mean": clip(p_mean), "p_rank": clip(p_rank), "lane_n": n, "evidence": basis}
        self._cache[key] = out
        return out


def online_predictions(t_clean: pd.DataFrame, cfg: Config) -> pd.Series:
    """Causal predictions (strictly earlier tenders only): what a daily-refreshed
    model would have said at each tender. Used for out-of-time evaluation."""
    t = t_clean.sort_values("tno")
    k = cfg.k_shrink

    def causal(keys):
        g = t.groupby(keys).y
        return g.cumcount().values, (g.cumsum() - t.y).values
    gn = np.arange(len(t)); gs = (t.y.cumsum() - t.y).values
    gl = (gs + 1) / (gn + 2)
    cn, cs = causal(["carrier"]); con, cos = causal(["carrier", "origin"]); cln, cls = causal(["carrier", "lane"])
    pc = (cs + k * gl) / (cn + k); pco = (cos + k * pc) / (con + k); pcl = (cls + k * pco) / (cln + k)
    return pd.Series(np.clip(pcl, cfg.p_floor, cfg.p_ceil), index=t.index).reindex(t_clean.index)


# =============================================================================
# Offers and cost-model calibration
# =============================================================================
def lane_offers(s: pd.DataFrame, r: pd.DataFrame, fuel: pd.Series) -> pd.DataFrame:
    carriers = sorted(r[r.basis.isin(["per_mile", "flat"])].SCAC.unique())
    base = s.dropna(subset=["dist"])[["SHIPMENT_GID", "ocity", "ost", "dcity", "dst", "pick", "dist"]]
    big = pd.concat([base.assign(SCAC=c) for c in carriers], ignore_index=True)
    m = asof_offers(big, r).dropna(subset=["basis"])
    m["total"] = base_cost(m, m.dist.values) + m.SHIPMENT_GID.map(fuel).values * m.dist.values
    m["rate_source"] = np.where(m.zone_used, "contract (state zone)", "contract (lane)")
    return m.dropna(subset=["total"])[["SHIPMENT_GID", "SCAC", "total", "rate_source"]]


def proxy_offers(s_hist: pd.DataFrame, s: pd.DataFrame, contract: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """For carriers with no usable contract rate on a lane (missing from the export or
    rated $0), use their median paid non-Spot cost on that lane in history."""
    h = s_hist[~s_hist.spot & s_hist.valid_cost]
    med = h.groupby(["lane", "actual"]).TOTAL_ACTUAL_COST.agg(["median", "size"])
    med = med[med["size"] >= cfg.proxy_min_obs]["median"]
    have = set(zip(contract.SHIPMENT_GID, contract.SCAC))
    by_lane = {}
    for (lane, car), v in med.items():
        by_lane.setdefault(lane, []).append((car, v))
    rows = [(gid, car, v, "proxy: median paid on this lane")
            for gid, lane in zip(s.SHIPMENT_GID, s.lane)
            for car, v in by_lane.get(lane, []) if (gid, car) not in have]
    return pd.DataFrame(rows, columns=["SHIPMENT_GID", "SCAC", "total", "rate_source"])


def calibrate_spot_curve(s: pd.DataFrame, contract: pd.DataFrame, t_clean: pd.DataFrame):
    """Spot price relative to the lane reference (median contract cost of carriers that
    move freight on the lane), by contract tenders tried first."""
    used = set(zip(t_clean.carrier, t_clean.lane))
    c = contract.merge(s[["SHIPMENT_GID", "lane"]], on="SHIPMENT_GID")
    c = c[[(a, l) in used for a, l in zip(c.SCAC, c.lane)]]
    lm = c.groupby("SHIPMENT_GID").total.median()
    v = s[s.spot & s.valid_cost].copy()
    v["lane_med"] = v.SHIPMENT_GID.map(lm)
    v = v.dropna(subset=["lane_med"])
    v["premium"] = v.TOTAL_ACTUAL_COST / v.lane_med - 1
    b1, b0 = np.polyfit(v.n_contract_tenders.clip(upper=8), v.premium, 1)
    table = v.groupby(v.n_contract_tenders.clip(upper=6)).premium.agg(
        shipments="size", median_premium="median", mean_premium="mean").round(3)
    return float(b0), float(b1), table


def calibrate_rounds(t_clean: pd.DataFrame, cfg: Config):
    """Actual vs predicted acceptance by round, for the first time each carrier is asked
    about a shipment. Ratios become the round multipliers used by the optimizer."""
    t = t_clean.sort_values("tno").copy()
    t["p"] = online_predictions(t_clean, cfg).loc[t.index]
    t["round"] = t.groupby("SHIPMENT_GID").cumcount() + 1
    x = t[~t.duplicated(["SHIPMENT_GID", "carrier"])]
    g = x.groupby(x["round"].clip(upper=4)).agg(tenders=("y", "size"), actual=("y", "mean"), predicted=("p", "mean"))
    g["factor"] = (g.actual / g.predicted).round(3)
    return tuple(g.factor.tolist()), g.reset_index()


def rejection_check(s: pd.DataFrame, contract: pd.DataFrame) -> pd.DataFrame:
    """On contract outcomes, is extra cost after rejections fully explained by the
    accepting carrier's contract rate? (If yes, no separate per-rejection penalty.)"""
    own = contract.set_index(["SHIPMENT_GID", "SCAC"]).total
    v = s[~s.spot & s.valid_cost & (s.contract_accepted == 1)].copy()
    v["c_actual"] = [own.get(k, np.nan) for k in zip(v.SHIPMENT_GID, v.actual)]
    v["c_planned"] = [own.get(k, np.nan) for k in zip(v.SHIPMENT_GID, v.planned)]
    v = v.dropna(subset=["c_actual", "c_planned"])
    v["failed"] = (v.n_contract_tenders - 1).clip(upper=5)
    rows = []
    for f, x in v.groupby("failed"):
        rows.append({"failed_tenders_before_accept": int(f), "shipments": len(x),
                     "paid_vs_own_contract_median_pct": round((x.TOTAL_ACTUAL_COST / x.c_actual - 1).median() * 100, 1),
                     "extra_vs_planned_usd_mean": round((x.TOTAL_ACTUAL_COST - x.c_planned).mean()),
                     "explained_by_rate_difference_usd_mean": round((x.c_actual - x.c_planned).mean())})
    return pd.DataFrame(rows)


# =============================================================================
# Sequence optimizer
# =============================================================================
def lane_reference(cands: list) -> float:
    """Reference price for Spot: median cost of carriers that actually move freight on the
    lane (any lane tender history). Paper rates from carriers never tendered on the lane
    are not market prices and would make Spot look cheap."""
    used = [c["cost"] for c in cands if c["lane_n"] > 0]
    pool = used if used else [c["cost"] for c in cands if c["rate_source"].startswith("contract")] or \
        [c["cost"] for c in cands]
    return float(np.median(pool))


def expected_cost(seq, lane_med: float, cfg: Config):
    """seq: [(cost, p_accept)], then Spot. Returns (expected USD, probability of Spot)."""
    ec, reach = 0.0, 1.0
    rf = cfg.round_factors
    for i, (cost, p) in enumerate(seq):
        p = min(p * rf[min(i, len(rf) - 1)], cfg.p_ceil)
        ec += reach * (cfg.admin_cost_per_tender + p * cost)
        reach *= 1 - p
    spot = lane_med * (1 + cfg.spot_base + cfg.spot_per_failed * len(seq))
    return ec + reach * spot, reach


def recommend(lane: str, origin: str, offers: pd.DataFrame, model: AcceptanceModel, cfg: Config,
              mode: str = "pilot") -> dict:
    """offers: rows (SCAC, total, rate_source) for one shipment.
    mode='pilot'  : first carrier needs >= min_lane_evidence clean lane tenders
    mode='explore': any carrier; low-evidence carriers ranked on a cautious estimate
    mode='naive'  : any carrier on the point estimate (v5-like upper bound)"""
    if offers.empty:
        return {"sequence": [], "expected_cost": None, "p_spot": 1.0, "lane_median_contract": None,
                "note": "No usable rate on this lane"}
    cands = []
    for o in offers.itertuples():
        e = model.estimate(o.SCAC, lane, origin)
        cands.append({"carrier": o.SCAC, "cost": float(o.total),
                      "p": e["p_mean"] if mode == "naive" else e["p_rank"], "p_mean": e["p_mean"],
                      "lane_n": e["lane_n"], "evidence": e["evidence"], "rate_source": o.rate_source,
                      "rule_carrier": o.SCAC in cfg.rule_carriers})
    lane_med = lane_reference(cands)
    if mode == "pilot":
        cands = [c for c in cands if c["lane_n"] >= cfg.min_lane_evidence]
    if mode == "pilot" and not any(c["p_mean"] >= cfg.pilot_min_first_acceptance for c in cands):
        return {"sequence": [], "expected_cost": None, "p_spot": None, "lane_median_contract": round(lane_med, 2),
                "insufficient_evidence": True,
                "note": "No priced carrier with enough lane evidence: keep current practice"}
    cands.sort(key=lambda c: expected_cost([(c["cost"], c["p"])], lane_med, cfg)[0])
    cands = cands[: cfg.max_candidates]
    spot_ec, _ = expected_cost([], lane_med, cfg)                            # option: Spot now
    best_seq, best_ec, best_ps = [], np.inf, 1.0
    for L in range(1, min(cfg.max_rounds, len(cands)) + 1):
        for perm in permutations(cands, L):
            if mode == "pilot" and perm[0]["p_mean"] < cfg.pilot_min_first_acceptance:
                continue
            ec, ps = expected_cost([(c["cost"], c["p"]) for c in perm], lane_med, cfg)
            if ec < best_ec - 1e-9:
                best_seq, best_ec, best_ps = list(perm), ec, ps
    if spot_ec < best_ec * (1 - cfg.spot_now_margin):
        best_seq, best_ec, best_ps = [], spot_ec, 1.0
    notes = []
    if not best_seq:
        notes.append("Go to Spot now: contract carriers on this lane rarely accept")
    else:
        cheapest = min(cands, key=lambda c: c["cost"])
        if best_seq[0]["carrier"] != cheapest["carrier"]:
            notes.append(f"Lowest rate {cheapest['carrier']} (${cheapest['cost']:,.0f}) is not first: "
                         f"estimated acceptance {cheapest['p']:.0%}")
        if any(c["rate_source"].startswith("proxy") for c in best_seq):
            notes.append("Includes a carrier priced by proxy (no usable contract rate in the export)")
        if any(c["rule_carrier"] for c in best_seq):
            notes.append("Includes a business-rule carrier (e.g. dedicated); confirm the designed preference")
    return {"sequence": best_seq, "expected_cost": round(best_ec, 2), "p_spot": round(best_ps, 3),
            "lane_median_contract": round(lane_med, 2), "insufficient_evidence": False, "note": "; ".join(notes)}


# =============================================================================
# Batch allocation (guardrail only: data shows no capacity decline on busy days)
# =============================================================================
def daily_capacity(t_clean: pd.DataFrame, q: float = 0.9) -> pd.Series:
    acc = t_clean[t_clean.y == 1]
    return acc.groupby(["carrier", acc.pick.dt.date]).size().groupby("carrier").quantile(q).round()


def allocate_day(recs: dict, capacity: pd.Series) -> pd.DataFrame:
    """recs: shipment -> recommend() output. When a carrier hits its daily cap, shipments
    with the largest cost gap between first and second carrier keep their first choice."""
    def regret(r):
        s = r["sequence"]
        return (s[1]["cost"] - s[0]["cost"]) if len(s) > 1 else np.inf
    used, rows = {}, []
    for gid, r in sorted(recs.items(), key=lambda kv: regret(kv[1]) if kv[1]["sequence"] else -1, reverse=True):
        seq = r["sequence"]
        pick = next((c for c in seq if used.get(c["carrier"], 0) < capacity.get(c["carrier"], 1)), None)
        if pick is None:
            rows.append({"shipment": gid, "first_carrier": None, "note": "Spot or capacity"})
            continue
        used[pick["carrier"]] = used.get(pick["carrier"], 0) + 1
        rows.append({"shipment": gid, "first_carrier": pick["carrier"],
                     "note": "" if pick is seq[0] else f"moved from {seq[0]['carrier']} (daily cap)"})
    return pd.DataFrame(rows)


# =============================================================================
# Diagnostics
# =============================================================================
PATHS = {
    "A": "Planned carrier accepted on first contract tender",
    "B": "Planned carrier declined, another contract carrier accepted",
    "C": "Contract tenders tried, ended in Spot",
    "D": "Planned carrier never tendered, another contract carrier accepted",
    "E": "Direct to Spot, no contract tender in OTM",
    "F": "Planned carrier tendered later in the sequence",
    "G": "No usable contract rate at planning (GENERIC)",
}


def decision_paths(s: pd.DataFrame, t_clean: pd.DataFrame) -> pd.Series:
    tendered = t_clean.groupby("SHIPMENT_GID").carrier.apply(set)
    out = []
    for r in s.itertuples():
        ts = tendered.get(r.SHIPMENT_GID, set())
        if r.planned == "GENERIC":
            out.append("G")
        elif r.spot and r.n_contract_tenders == 0:
            out.append("E")
        elif r.spot:
            out.append("C")
        elif r.first_tendered == r.planned:
            out.append("A" if r.n_contract_tenders == 1 else "B")
        elif r.planned not in ts:
            out.append("D")
        else:
            out.append("F")
    return pd.Series(out, index=s.index)


def path_d_evidence(s: pd.DataFrame, contract: pd.DataFrame):
    """Indirect evidence on 'changed before tender' without change history."""
    own = contract.set_index(["SHIPMENT_GID", "SCAC"]).total
    d = s[s.path == "D"].copy()
    d["c_first"] = [own.get(k, np.nan) for k in zip(d.SHIPMENT_GID, d.first_tendered)]
    d["c_plan"] = [own.get(k, np.nan) for k in zip(d.SHIPMENT_GID, d.planned)]
    v = d.dropna(subset=["c_first", "c_plan"])
    diff = v.c_first / v.c_plan - 1
    summary = pd.DataFrame([{
        "shipments": len(d), "with_both_contract_rates": len(v),
        "first_tendered_dearer_than_planned_pct": round((diff > 0.005).mean() * 100, 1),
        "first_tendered_cheaper_pct": round((diff < -0.005).mean() * 100, 1),
        "median_rate_difference_pct": round(diff.median() * 100, 1),
        "planned_carrier_has_no_contract_rate_pct": round(d.c_plan.isna().mean() * 100, 1)}])
    by_mill = (s[s.path.isin(list("ABDF"))].groupby("origin")
               .agg(shipments=("path", "size"), D_share_pct=("path", lambda p: round((p == "D").mean() * 100, 1)))
               .query("shipments >= 80").sort_values("D_share_pct", ascending=False).reset_index())
    return summary, by_mill


def paper_rates(t_clean: pd.DataFrame, s: pd.DataFrame, contract: pd.DataFrame) -> pd.DataFrame:
    """Contract offers on lanes where the carrier was never tendered in the period:
    the rate exists on paper, but there is no evidence the carrier serves the lane."""
    tendered = set(zip(t_clean.carrier, t_clean.lane))
    o = contract.merge(s[["SHIPMENT_GID", "lane"]], on="SHIPMENT_GID")
    o["tendered_on_lane"] = [(c, l) in tendered for c, l in zip(o.SCAC, o.lane)]
    lm = o.groupby("SHIPMENT_GID").total.transform("median")
    o["vs_lane_median_pct"] = (o.total / lm - 1) * 100
    cheapest = o.loc[o.groupby("SHIPMENT_GID").total.idxmin()]
    return pd.DataFrame([{
        "contract_offers": len(o),
        "offers_from_carriers_never_tendered_on_lane_pct": round((~o.tendered_on_lane).mean() * 100, 1),
        "median_offers_per_shipment": float(o.groupby("SHIPMENT_GID").size().median()),
        "median_offers_with_lane_tender_history": float(o[o.tendered_on_lane].groupby("SHIPMENT_GID").size().median()),
        "cheapest_offer_is_never_tendered_carrier_pct": round((~cheapest.tendered_on_lane).mean() * 100, 1),
        "never_tendered_offers_vs_lane_median_pct": round(o[~o.tendered_on_lane].vs_lane_median_pct.median(), 1),
        "tendered_offers_vs_lane_median_pct": round(o[o.tendered_on_lane].vs_lane_median_pct.median(), 1)}])


def data_checks(t_raw, r, s, offers) -> pd.DataFrame:
    usable = set(r[r.basis.isin(["per_mile", "flat"])].SCAC)
    zero_only = sorted(set(r[r.basis == "zero"].SCAC) - usable)
    missing = sorted(set(t_raw.carrier) - set(r.SCAC))
    contract_ids = offers[offers.rate_source.str.startswith("contract")].SHIPMENT_GID
    rows = [
        ("Spot-award confirmations removed from acceptance data", int(t_raw.spot_confirm.sum())),
        ("Tender carriers missing from the rate export (proxy-priced)", ", ".join(missing) or "-"),
        ("Carriers rated only at $0 (treated as business-rule)", ", ".join(zero_only) or "-"),
        ("Shipments with measured distance (audit)", f"{(s.dist_source == 'measured').mean():.1%}"),
        ("Shipments with any distance", f"{s.dist.notna().mean():.1%}"),
        ("Shipments with >=1 contract offer", f"{s.SHIPMENT_GID.isin(contract_ids).mean():.1%}"),
        ("Rate rows usable (per mile or flat)", int(r.basis.isin(["per_mile", "flat"]).sum())),
        ("Rate rows excluded ($0 or $20-$100 ambiguous)", int((~r.basis.isin(["per_mile", "flat"])).sum())),
    ]
    return pd.DataFrame(rows, columns=["check", "result"])


def validate_rates(s: pd.DataFrame, contract: pd.DataFrame) -> pd.DataFrame:
    """Rebuilt contract cost vs what OTM planned and what was paid (non-Spot)."""
    own = contract.set_index(["SHIPMENT_GID", "SCAC"]).total
    out = []
    for label, car, tgt, mask in (
            ("planned carrier vs OTM planned cost", "planned", "PLANNED_COST",
             (s.PLANNED_COST > 0) & (s.PLANNED_COST < 20_000)),
            ("actual carrier vs paid (non-Spot)", "actual", "TOTAL_ACTUAL_COST", ~s.spot & s.valid_cost)):
        v = s[mask].copy()
        v["c"] = [own.get(k, np.nan) for k in zip(v.SHIPMENT_GID, v[car])]
        ratio = (v.c / v[tgt]).dropna()
        out.append({"comparison": label, "shipments": len(ratio), "median_ratio": round(ratio.median(), 3),
                    "within_5pct": f"{(ratio.sub(1).abs() < .05).mean():.1%}",
                    "within_10pct": f"{(ratio.sub(1).abs() < .10).mean():.1%}"})
    return pd.DataFrame(out)


# =============================================================================
# Evaluation (out of time: learn Jul-Sep, test Oct-Nov)
# =============================================================================
def _auc(y, p):
    y = np.asarray(y); p = np.asarray(p)
    order = np.argsort(p); ranks = np.empty(len(p)); ranks[order] = np.arange(1, len(p) + 1)
    _, inv, cnt = np.unique(p, return_inverse=True, return_counts=True)        # average ties
    sums = np.bincount(inv, weights=ranks); ranks = (sums / cnt)[inv]
    n1 = y.sum(); n0 = len(y) - n1
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def evaluate_acceptance(t_clean: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    tr = t_clean[t_clean.pick < cfg.train_end]
    te = t_clean[t_clean.pick >= cfg.train_end].copy()
    static = AcceptanceModel(cfg).fit(tr)
    te["p_static"] = [static.estimate(c, l, o)["p_mean"] for c, l, o in zip(te.carrier, te.lane, te.origin)]
    te["p_online"] = online_predictions(t_clean, cfg).loc[te.index]
    first = te.groupby("SHIPMENT_GID").tno.transform("min") == te.tno
    brier = lambda y, p: float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))
    rows = []
    for col, name in (("p_static", "static (fit once; v3-v5 method)"), ("p_online", "online (daily refresh; v6)")):
        rows.append({"model": name, "AUC": round(_auc(te.y, te[col]), 3), "Brier": round(brier(te.y, te[col]), 3),
                     "AUC_first_tender": round(_auc(te.y[first], te[col][first]), 3)})
    rows.append({"model": "network average", "AUC": 0.5, "Brier": round(brier(te.y, np.full(len(te), tr.y.mean())), 3),
                 "AUC_first_tender": 0.5})
    return pd.DataFrame(rows)


def evaluate_dollars(s, t_clean, offers, cfg):
    """Model-based expected cost in the test period under three policies, versus the
    status quo (the carrier planners actually tendered first, then the model's best
    follow-up). Every sequence is scored on the same point-estimate acceptance."""
    model = AcceptanceModel(cfg).fit(t_clean[t_clean.pick < cfg.train_end])
    te = s[(s.pick >= cfg.train_end) & s.valid_cost & (s.planned != "GENERIC") & s.first_tendered.notna()]
    by = {g: x for g, x in offers[offers.SHIPMENT_GID.isin(te.SHIPMENT_GID)].groupby("SHIPMENT_GID")}
    rows = []
    for r in te.itertuples():
        o = by.get(r.SHIPMENT_GID)
        if o is None or len(o) < 2 or r.first_tendered not in set(o.SCAC):
            continue
        lane_med = lane_reference([{"cost": float(x.total), "lane_n": model.estimate(x.SCAC, r.lane, r.origin)["lane_n"],
                                    "rate_source": x.rate_source} for x in o.itertuples()])
        first = o[o.SCAC == r.first_tendered]
        p0 = model.estimate(r.first_tendered, r.lane, r.origin)["p_mean"]
        # status quo: planner's first carrier, then the best follow-up starting one round later
        tail = recommend(r.lane, r.origin, o[o.SCAC != r.first_tendered], model, cfg, mode="explore")
        tseq = [(c["cost"], c["p_mean"]) for c in tail["sequence"]][: cfg.max_rounds - 1]
        ec_t, reach = 0.0, 1.0
        rf = cfg.round_factors
        for i, (cost, p) in enumerate(tseq):
            p = min(p * rf[min(i + 1, len(rf) - 1)], cfg.p_ceil)
            ec_t += reach * p * cost; reach *= 1 - p
        ec_t += reach * lane_med * (1 + cfg.spot_base + cfg.spot_per_failed * (1 + len(tseq)))
        res = {"SHIPMENT_GID": r.SHIPMENT_GID, "lane": r.lane, "actual_paid": r.TOTAL_ACTUAL_COST,
               "status_quo_ec": None}
        p0 = min(p0 * cfg.round_factors[0], cfg.p_ceil)
        res["status_quo_ec"] = p0 * float(first.total.iloc[0]) + (1 - p0) * ec_t
        for mode in ("pilot", "explore", "naive"):
            rec = recommend(r.lane, r.origin, o, model, cfg, mode=mode)
            seq = rec["sequence"]
            ec = expected_cost([(c["cost"], c["p_mean"]) for c in seq], lane_med, cfg)[0]
            changed = (seq[0]["carrier"] if seq else "SPOT") != r.first_tendered
            if mode == "pilot" and (rec.get("insufficient_evidence") or ec >= res["status_quo_ec"] * (1 - cfg.pilot_min_gain)):
                ec, changed = res["status_quo_ec"], False      # do no harm: keep today's choice
            res[f"{mode}_ec"] = ec
            res[f"{mode}_changed"] = changed
            res[f"{mode}_first_lane_n"] = (seq[0]["lane_n"] if seq else None) if changed else None
        rows.append(res)
    d = pd.DataFrame(rows)
    summ = []
    for mode, label in (("pilot", "Pilot-grade: proven carriers only, first accepts >=50%, change if >=2% better"),
                        ("explore", "Explore: cold carriers on cautious estimate"),
                        ("naive", "Naive: cold carriers on point estimate (v5-like)")):
        summ.append({"policy": label, "shipments": len(d),
                     "status_quo_expected_usd": round(d.status_quo_ec.sum()),
                     "policy_expected_usd": round(d[f"{mode}_ec"].sum()),
                     "model_estimated_reduction_pct": round((1 - d[f"{mode}_ec"].sum() / d.status_quo_ec.sum()) * 100, 1),
                     "first_carrier_changed_pct": round(d[f"{mode}_changed"].mean() * 100, 1),
                     "median_lane_tenders_of_new_first_carrier":
                         float(d.loc[d[f"{mode}_changed"], f"{mode}_first_lane_n"].median())})
    check = pd.DataFrame([{"check": "status-quo expected cost vs actually paid (same test shipments)",
                           "expected_usd": round(d.status_quo_ec.sum()), "actual_paid_usd": round(d.actual_paid.sum()),
                           "paid_over_expected": round(d.actual_paid.sum() / d.status_quo_ec.sum(), 3)}])
    return pd.DataFrame(summ), check, d


def lane_recommendations(s, t_clean, offers, cfg, min_shipments: int = 20) -> pd.DataFrame:
    model = AcceptanceModel(cfg).fit(t_clean)
    vol = s.groupby("lane").size()
    latest = s[s.SHIPMENT_GID.isin(offers.SHIPMENT_GID)].sort_values("pick").groupby("lane").tail(1)
    first = t_clean.sort_values("tno").groupby("SHIPMENT_GID").carrier.first()
    usual = (s.assign(f=s.SHIPMENT_GID.map(first)).dropna(subset=["f"])
             .groupby("lane").f.agg(lambda x: x.value_counts().index[0]))
    by = {g: x for g, x in offers[offers.SHIPMENT_GID.isin(latest.SHIPMENT_GID)].groupby("SHIPMENT_GID")}
    rows = []
    for r in latest.itertuples():
        if vol.get(r.lane, 0) < min_shipments or r.SHIPMENT_GID not in by:
            continue
        rec = recommend(r.lane, r.origin, by[r.SHIPMENT_GID], model, cfg, mode="pilot")
        seq = rec["sequence"]
        cu = usual.get(r.lane)
        ce = model.estimate(cu, r.lane, r.origin) if isinstance(cu, str) else None
        rows.append({
            "lane": r.lane, "shipments": int(vol[r.lane]), "current_usual_first": cu,
            "current_first_acceptance": round(ce["p_mean"], 2) if ce else None,
            "current_first_evidence": ce["evidence"] if ce else "",
            "recommended_sequence": ("Keep current practice (insufficient evidence)" if rec.get("insufficient_evidence")
                                     else (" -> ".join(c["carrier"] for c in seq) + " -> Spot") if seq else "Spot now"),
            "recommended_first_acceptance": round(seq[0]["p_mean"], 2) if seq else None,
            "recommended_first_evidence": seq[0]["evidence"] if seq else "",
            "recommended_first_cost": round(seq[0]["cost"]) if seq else None,
            "recommended_first_rate_source": seq[0]["rate_source"] if seq else "",
            "expected_cost": rec["expected_cost"], "p_spot": rec["p_spot"],
            "change_vs_today": (not rec.get("insufficient_evidence")) and (seq[0]["carrier"] if seq else "SPOT") != cu,
            "note": rec["note"]})
    return pd.DataFrame(rows).sort_values(["change_vs_today", "shipments"], ascending=[False, False])


# =============================================================================
# Slots for the two missing data sets
# =============================================================================
CHANGE_HISTORY_COLUMNS = ["SHIPMENT_GID", "CHANGE_TIME", "CHANGED_BY", "OLD_SERVPROV", "NEW_SERVPROV"]
TENDER_TIME_COLUMNS = ["TENDER_TRANSACTION_NO", "SENT_TIME", "RESPONSE_TIME", "RESPOND_BY_TIME", "DECLINE_REASON"]


def load_change_history(path: str) -> pd.DataFrame:
    """When available: splits path D into planner change vs system re-plan
    (CHANGED_BY = user vs system/agent) and dates each change against pickup."""
    h = pd.read_excel(path, dtype=str)
    missing = [c for c in CHANGE_HISTORY_COLUMNS if c not in h.columns]
    if missing:
        raise ValueError(f"Change history is missing columns: {missing}")
    h["CHANGE_TIME"] = pd.to_datetime(h.CHANGE_TIME, errors="coerce")
    h["by_system"] = h.CHANGED_BY.str.contains("SYSTEM|AGENT|DBA", case=False, na=False)
    return h


def load_tender_times(path: str) -> pd.DataFrame:
    """When available: replaces Config.max_rounds with (hours to pickup / hours per round),
    turns the Spot curve into a function of hours to pickup, and sets response windows."""
    x = pd.read_excel(path, dtype=str)
    missing = [c for c in TENDER_TIME_COLUMNS if c not in x.columns]
    if missing:
        raise ValueError(f"Tender timestamps are missing columns: {missing}")
    for c in ("SENT_TIME", "RESPONSE_TIME", "RESPOND_BY_TIME"):
        x[c] = pd.to_datetime(x[c], errors="coerce")
    x["response_hours"] = (x.RESPONSE_TIME - x.SENT_TIME).dt.total_seconds() / 3600
    return x


# =============================================================================
# Main
# =============================================================================
def prepare(tender_path, cost_path, rate_path, audit_path, cfg: Config | None = None):
    cfg = cfg or Config()
    costs = load_costs(cost_path)
    t_raw = load_tenders(tender_path, costs)
    t_clean = t_raw[~t_raw.spot_confirm].copy()
    r = load_rates(rate_path)
    a = load_audit(audit_path)
    s = build_shipments(t_clean, t_raw, costs, r, a, origin_states(t_raw, r, a), cfg)
    s = s[s.planned.notna()].reset_index(drop=True)
    fuel = pd.Series(fuel_for(s.pick, fuel_table(a), cfg), index=s.SHIPMENT_GID)
    contract = lane_offers(s, r, fuel)
    cfg.rule_carriers = set(r[r.basis == "zero"].SCAC) - set(r[r.basis.isin(["per_mile", "flat"])].SCAC)
    proxy = proxy_offers(s[s.pick < cfg.train_end], s, contract, cfg)
    offers = pd.concat([contract, proxy], ignore_index=True)
    cfg.spot_base, cfg.spot_per_failed, spot_table = calibrate_spot_curve(s, contract, t_clean)
    cfg.round_factors, round_table = calibrate_rounds(t_clean[t_clean.pick < cfg.train_end], cfg)
    s["path"] = decision_paths(s, t_clean)
    s.attrs["round_table"] = round_table
    return cfg, t_raw, t_clean, r, a, s, contract, offers, spot_table


def run(tender_path, cost_path, rate_path, audit_path, out_path="v6_outputs.xlsx"):
    cfg, t_raw, t_clean, r, a, s, contract, offers, spot_table = prepare(tender_path, cost_path, rate_path, audit_path)
    s["delta"] = s.TOTAL_ACTUAL_COST - s.PLANNED_COST
    ok = s.valid_cost & (s.PLANNED_COST > 0) & (s.PLANNED_COST < 20_000)
    paths = s.groupby("path").size().to_frame("shipments")
    paths["share_pct"] = (paths.shipments / len(s) * 100).round(1)
    paths["median_change_vs_planned_pct"] = s[ok].groupby("path").apply(
        lambda x: (x.delta / x.PLANNED_COST).median() * 100).round(1)
    paths["total_change_vs_planned_usd"] = s[ok].groupby("path").delta.sum().round()
    paths.insert(0, "description", paths.index.map(PATHS))
    dollars, check, _ = evaluate_dollars(s, t_clean, offers, cfg)
    d_sum, d_mill = path_d_evidence(s, contract)
    results = {
        "Data checks": data_checks(t_raw, r, s, offers),
        "Paper rates": paper_rates(t_clean, s, contract),
        "Rate validation": validate_rates(s, contract),
        "Acceptance backtest": evaluate_acceptance(t_clean, cfg),
        "Rejection check": rejection_check(s, contract),
        "Spot curve": spot_table.reset_index().rename(columns={"n_contract_tenders": "contract_tenders_tried"}),
        "Round factors": s.attrs["round_table"],
        "Dollar backtest": dollars,
        "Cost model check": check,
        "Decision paths": paths.reset_index(),
        "Path D evidence": d_sum,
        "Path D by mill": d_mill,
        "Lane recommendations": lane_recommendations(s, t_clean, offers, cfg),
        "Settings": pd.DataFrame([{"setting": k, "value": str(v)} for k, v in vars(cfg).items()]),
    }
    with pd.ExcelWriter(out_path) as xw:
        for name, df in results.items():
            df.to_excel(xw, sheet_name=name[:31], index=False)
    for name in ("Data checks", "Paper rates", "Rate validation", "Acceptance backtest", "Rejection check",
                 "Spot curve", "Round factors", "Dollar backtest", "Cost model check", "Decision paths", "Path D evidence"):
        print(f"\n== {name} ==\n{results[name].to_string(index=False)}")
    print(f"\nSpot curve: {cfg.spot_base:.1%} + {cfg.spot_per_failed:.1%} per failed contract tender")
    print(f"Saved {out_path}")
    return results


if __name__ == "__main__":
    args = sys.argv[1:] or ["tender_activity_report.xlsx", "shipment_cost_analysis.xlsx",
                            "tl_rate_export.xlsx", "audit_report.xlsx"]
    run(*args)
