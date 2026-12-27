# AI Tender — FTL Tender Copilot (v5)

## v5 — contract rates replace the rate proxy

`tender_copilot_v5.py` extends v4 with a contract-rate loader for the
TL Rate Export, plus an Audit Report distance/fuel loader:

- **Mixed rate semantics**: small `COST` values are USD/mile, large
  values are flat lane rates; zero and ambiguous middle-band costs are
  dropped, `MIN_COST` is applied as a floor, blank expiration dates are
  treated as open-ended, and rates are filtered to the pricing window
  (latest effective date per lane+carrier wins). State-level zone rates
  (destination city "-") fill lanes without an exact-city rate.
- **Distance normalization**: per-mile rates are converted with the
  audit median lane distance where available; otherwise implied miles
  from median planned cost over the median per-mile offer, scaled by
  the audit-validated true/implied ratio. Lanes with neither keep only
  flat-rate offers.
- **Fuel uplift**: contract rates are scaled by the audit median
  fuel/base-cost ratio so they compare with total planned cost.
- **Fallback + coverage**: contract rates win per lane+carrier; the v4
  proxy fills the rest, and coverage (lanes, shipments, miles source)
  is printed on every run. Backtest and lane recommendations use the
  merged rate table. Expected-cost deltas remain model-based estimates,
  not savings claims — most recommended first carriers have thin lane
  history, so evidence-based changes are reported separately.

Run inside the approved environment only; never commit customer data
or outputs. Still needed: carrier change records (who changed, when)
and tender sent/response timestamps.

## v4 — decision paths + dollar calibration

`tender_copilot_v4.py` merges the v2 expected-cost engine with
the v3 learned acceptance model and links tender history to shipment
costs by shipment ID:

- **Decision-path diagnostic**: every shipment is classified by whether
  the planned carrier was tendered first, later, or never — separating
  "declined, then changed" from "changed before any tender".
- **Rate proxy**: per lane+carrier rate from OTM planned cost, else
  median non-spot actual; implausible or thinly observed rates are
  excluded, and spot is benchmarked to the lane median, not the
  cheapest rate.
- **Calibrated dollars**: cost per rejected round and an escalating
  spot premium are estimated from the linked data (`calibrate()`),
  replacing the v2 guesses.
- **Backtest**: out-of-time acceptance accuracy, tender attempts, and
  a model-based expected-cost comparison (an estimate on a rate
  proxy, not a savings claim).

Run inside the approved environment only; never commit customer data
or outputs. Contract rates arrived in v5; still needed: carrier
change records (who changed, when) and tender timestamps.

## v3 — acceptance model learned from tender history

`tender_copilot_v3.py` supersedes the v2 acceptance layer:

- Layer 2 is **learned from OTM tender history** (accepted / rejected /
  expired per tender attempt) instead of hand-set coefficients.
  Hierarchical shrinkage: lane+carrier → carrier+origin mill → carrier
  → global, with shrinkage strength chosen on an out-of-time test.
- Layer 5 uses an **empirical daily capacity** per carrier (90th
  percentile of accepted loads per pickup day) as a soft cap.
- Built-in **out-of-time backtest**: train on earlier months, test on
  later months; reports AUC/Brier and average tender attempts under
  actual vs. model ordering.
- Still `[CALIBRATE]`: per-lane carrier rates, rejection/spot costs in
  USD, and tender sent/response timestamps for wait time per round.
  Without rates, the sequence minimizes expected tender attempts.

Run inside the approved environment only; do not publish customer data
or customer-identifying outputs. The v2 expected-cost engine
(`algorithm.py`) and the demo UI (`index.html`) remain below.

A from-scratch tendering algorithm for full-truckload (FTL),
mostly 1 order = 1 truck. For each shipment it recommends the tender
sequence with the **lowest expected total cost** (rate + rejection risk
→ spot), then allocates a whole batch without overloading any carrier.

> ⚠️ Synthetic data only in this repo. Real client data must stay
> inside the IBM environment — never commit it here.

## Five layers

| # | Layer | What it does | Fill in when real data arrives |
|---|---|---|---|
| 1 | Data hygiene | Drops OTM placeholder rates (e.g. 999,999.99); flags per-lane rate outliers (Tukey IQR) | Rate table |
| 2 | Acceptance model | Lane+carrier history, shrunk toward carrier level, then portfolio average; every prediction states its basis (e.g. "30 tenders on this lane") | Tender history: who was tendered, accept/decline |
| 3 | Expected cost | In USD, not a score: rate × acceptance + rejection cost + final spot cost | Rejection cost, spot premium |
| 4 | Tender sequence | Cheapest expected-cost order; fewer lead-time hours → fewer tender rounds | OTM response window per round |
| 5 | Batch allocation | Per-carrier daily capacity caps; shipments with the largest regret (worst second-best option) get their first choice first | Carrier capacity + allocation commitments |

## Key finding (synthetic test, verified)

A $1,050 / high acceptance · B $980 / low acceptance · C $1,020 / medium.
The optimal sequence depends on **what one rejection actually costs**:

| Rejection cost | Lead time | Optimal sequence | Expected cost |
|---:|---:|---|---:|
| $0 | 24h | B → C → A | $1,000.31 |
| $120 | 24h | B → C → A | $1,052.77 |
| $200 | 24h | A → C → B | $1,069.94 |
| $300 | 24h | A → C → B | $1,079.24 |
| any | 4h | A only | — |

Plainly: with plenty of time and cheap rejections, trying the cheapest
carrier first wins. When a rejection is expensive — planner rework, lost
lead time, spot getting pricier near pickup — or time is tight, tender
the most reliable carrier first. "Cheapest ≠ cheapest overall" is only
true under those conditions.

**The rejection cost is the single most important number to
calibrate from real data. Do not guess it.**

## Calibration — parameters marked `[CALIBRATE]`

In `Config` (algorithm.py): `prior_strength`, `global_accept_prior`,
`spot_premium`, `hours_per_tender_round`, `reject_round_cost`,
`spot_escalation_per_round`. Replace with values learned from
tender history once the data owner's export arrives.

## When the data arrives

1. `load_tender_history(path)` — required fields are listed in
   `TENDER_HISTORY_SCHEMA` (shipment_id, lane, carrier, tender_seq,
   tender_time, response, pickup_date, planned_cost, actual_cost,
   changed_by). Column names to confirm with the data owner.
2. Estimate from the data: rejection cost, spot premium, and how much
   spot escalates as pickup approaches.
3. Backtest: compare actual outcomes vs. what the algorithm would have
   tendered.

## Run

```bash
pip install -r requirements.txt
python3 algorithm.py
```

Demo uses synthetic data only (seed 7): Layer 1 drops the 999,999.99
placeholder; Layers 2–4 rank B → C → A at the default $120 rejection
cost; Layer 5 moves overflow loads from B to C when B's capacity (4)
fills.

## v6 — clean labels, online model, honest range (`tender_copilot_v6.py`)

v6 fixes five issues found by re-checking v3–v5 against the raw exports:

1. **Spot-confirmation contamination removed.** A Spot award is confirmed
   in OTM with an ordinary tender to the winner; those acceptances
   (~10% of all acceptances in the Jul–Nov 2026 data) are not contract
   acceptances and are excluded before learning. Some carriers' true
   contract acceptance is far lower than the contaminated figure.
2. **No double-counted rejection cost.** On contract outcomes carriers
   are paid their own contract rate, so the extra cost after a rejection
   is the next carrier's rate difference — already priced by the sequence
   optimizer. The real cost of delay is modeled as (a) lower acceptance
   when a carrier is asked later in the sequence (round factors) and
   (b) a Spot premium that rises per failed contract tender. "Go to
   Spot now" is an explicit option.
3. **Paper rates flagged.** About two-thirds of contract offers come
   from carriers never tendered on that lane in five months. Pilot mode
   only allows an evidence-backed first carrier (≥5 clean lane tenders,
   ≥50% acceptance, ≥2% expected gain); low-evidence carriers are
   ranked on a pessimistic posterior quantile in explore mode.
4. **Spot reference price** uses only carriers that actually move
   freight on the lane, so unused paper rates cannot make Spot look
   artificially cheap.
5. **Online acceptance model.** Hierarchical shrinkage (lane+carrier →
   carrier+origin → carrier → network, K=3) updated causally with every
   tender, as a daily-refreshed production model would be. First-tender
   AUC improved from 0.851 (frozen) to 0.874 (online) out of time.

Rates are priced as of the pickup date (per-mile vs flat basis,
MIN_COST floor, state-zone fallback, 2999 expiration dates capped) with
a weekly per-mile fuel table that is the same for all carriers.
Carriers missing from the rate export, or rated at $0 (e.g. dedicated
fleets), get a clearly labelled proxy cost instead of being dropped.

Evaluation (train Jul–Sep, test Oct–Nov, 3,733 shipments) reports a
range, not a point claim: pilot-grade policy ≈2.1% model-estimated
expected-cost reduction changing the first carrier on ≈20% of loads;
allowing cold carriers ≈10.3–10.8%. The gap is the value of proving
whether paper rates are real — that is what a pilot is for. Actual paid
was 3.9% above the model's status-quo estimate on the same shipments.
All dollar figures are model-based estimates, not measured savings.

Inputs: Tender Activity Report, shipment cost analysis, TL Rate Export,
Audit Report (distance + fuel per mile). Loaders are ready for carrier
change history and tender timestamps when those become available.
Client data and outputs stay in the approved environment; only code is
published here.

```bash
python3 tender_copilot_v6.py tender_activity_report.xlsx \
  shipment_cost_analysis.xlsx tl_rate_export.xlsx audit_report.xlsx
```

## v7 — leakage-free backtest, online headline (`tender_copilot_v7.py`)

v7 applies the fixes from the independent verification of v6; the model
itself (clean labels, round-decay + Spot-escalation curves, paper-rate
guardrails, rate engine) is unchanged:

1. **No calibration leakage.** The dollar backtest now calibrates the
   Spot-escalation curve, lane distances and the paper-rate reference on
   the train period only (Jul–Sep 2026). Train-period implied distance
   uses both planned and actual per-mile carriers to widen lane coverage.
2. **Online headline.** The dollar backtest headline uses the
   daily-updated acceptance model v6 advocates; the frozen static model
   is reported alongside. On 3,143 held-out shipments the honest range
   is pilot-grade ≈2.9% (online; 2.5% static) vs ≈8.9% explore /
   ≈9.5% naive if paper rates prove real. The sample is smaller than
   v6's 3,733 because test-period distances may no longer set lane
   geometry, so figures are not directly comparable to v6's
   2.1% / 10.3% / 10.8%. **Quote the pilot figure externally**; the
   upper end is the pilot's question, not a promise. All figures are
   model-based estimates, not measured savings.
3. **Workbook and code match.** The observed-outcome check (planner
   matched the recommendation vs not; observational, not causal) and a
   plain-language Read-me sheet are now generated by the code.
4. **Correct lane split.** Lane summary reports change-first (including
   direct-to-Spot as a subcategory) vs keep (including
   insufficient-evidence), no double counting: 42 change (1 direct to
   Spot) / 79 keep (3 insufficient evidence) of 121 lanes.
5. **Position effect** is stated only as round factors (actual vs
   model-predicted acceptance by round).

```bash
python3 tender_copilot_v7.py tender_activity_report.xlsx \
  shipment_cost_analysis.xlsx tl_rate_export.xlsx audit_report.xlsx
```
