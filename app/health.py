"""Health score and maintenance tier, version 2.

Shared by the app and the notebook, so both always use the same rules.

Why version 2 (thesis Table 3.4 used 40 % SE + 35 % (1 - P(severe)) + 25 % vol. eff.):
- Weak leakage was ignored: only P(severe) entered the score.
- System efficiency (SE) is already one of the 36 model inputs; adding it again
  counted the same evidence twice.
- A missing volumetric efficiency was replaced by 95 %, which added points
  that were never measured.
"""

# Severity of weak leakage relative to severe leakage (= 1.0).
# Chosen so that a confident weak-leakage prediction lands in WATCH (score 60 to 75):
# that needs a value between 0.25 and 0.40.
WEAK_SEVERITY = 0.35

# Volumetric efficiency scale (only used when the operator measured it).
VOL_EFF_WORN = 85.0   # below 85 % = worn -> score 0 (test-field practice at IH Insight Hydraulics)
VOL_EFF_GOOD = 93.0   # above 93 % = healthy -> score 100 (same source)
VOL_WEIGHT = 0.30     # share of the score when vol. eff. is measured

TIERS = [  # (minimum score, tier, action)
    (75, "NORMAL", "NORMAL OPERATION"),
    (60, "WATCH", "PLAN MAINTENANCE"),
    (40, "CAUTION", "EXPEDITED MAINTENANCE"),
    (0, "URGENT", "IMMEDIATE ACTION REQUIRED"),
]


def expected_severity(proba):
    """0 = healthy, 1 = severe leakage. proba = [P(none), P(weak), P(severe)]."""
    return WEAK_SEVERITY * proba[1] + proba[2]


def volumetric_score(vol_eff):
    scaled = (vol_eff - VOL_EFF_WORN) / (VOL_EFF_GOOD - VOL_EFF_WORN) * 100
    return min(100.0, max(0.0, scaled))


def health_score(proba, vol_eff=None):
    leakage_score = 100 * (1 - expected_severity(proba))
    if vol_eff is None:
        score = leakage_score          # nothing is invented when not measured
    else:
        score = (1 - VOL_WEIGHT) * leakage_score + VOL_WEIGHT * volumetric_score(vol_eff)
    return int(round(min(100, max(0, score))))


def urgency_tier(score):
    for minimum, tier, action in TIERS:
        if score >= minimum:
            return tier, action
