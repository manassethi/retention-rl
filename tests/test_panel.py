"""Panel builder on hand-made toy transactions (spec Section 8 tests)."""
import numpy as np
import pandas as pd
import pytest

from retention_rl.data.panel import add_engagement, add_levels, build_user_months

END = pd.Timestamp("2017-03-31")


def row(msno, td, ed, paid=149, lst=149, cancel=0, days=30):
    return dict(msno=msno, payment_method_id=41, payment_plan_days=days, plan_list_price=lst,
                actual_amount_paid=paid, is_auto_renew=1, transaction_date=td,
                membership_expire_date=ed, is_cancel=cancel)


def build(rows, end=END):
    txn = pd.DataFrame(rows)
    ends = pd.Series(end, index=txn["msno"].unique())
    months, stats = build_user_months(txn, ends)
    return months, stats


def user(months, msno):
    return months[months.msno == msno].sort_values("t").reset_index(drop=True)


def test_regular_renewals_then_churn_and_actions():
    m, _ = build([row("A", 20160101, 20160131), row("A", 20160131, 20160302, paid=99),
                  row("A", 20160302, 20160401)])
    a = user(m, "A")
    assert list(a.t) == [1, 2, 3]
    assert list(a.cancel) == [0, 0, 1]          # no payment within 30 days of 2016-04-01
    assert list(a.action) == ["full", "partial", "full"]
    assert a.d[1] == pytest.approx(1 - 99 / 149)
    assert list(a.since_offer) == [4, 4, 1]     # month 3 comes one month after the month-2 offer


def test_gap_of_30_days_is_churn_and_panel_stops():
    m, stats = build([row("B", 20160101, 20160131), row("B", 20160301, 20160331)])  # gap 30 days
    b = user(m, "B")
    assert list(b.cancel) == [1] and len(b) == 1
    assert stats["users_returning_after_churn"] == 1


def test_gap_of_29_days_is_renewal():
    m, _ = build([row("C", 20160101, 20160131), row("C", 20160229, 20160330)])  # gap 29 days
    assert list(user(m, "C").cancel) == [0, 1]


def test_censoring_when_window_not_seen():
    m, _ = build([row("D", 20170301, 20170331)])
    assert np.isnan(user(m, "D").cancel[0])
    # expiry + 29 days exactly on the last date: outcome known
    m, _ = build([row("D2", 20170201, 20170302)])
    assert user(m, "D2").cancel[0] == 1


def test_cancel_row_moves_expiry_earlier():
    base = [row("E", 20160101, 20160131), row("E", 20160110, 20160110, cancel=1)]
    m, _ = build(base + [row("E", 20160209, 20160310)])   # 30 days after the cancel's expiry
    e = user(m, "E")
    assert e.cancel[0] == 1 and e.eff_expire[0] == pd.Timestamp("2016-01-10")
    m, _ = build(base + [row("E", 20160205, 20160306)])   # 26 days after: renewal
    assert user(m, "E").cancel[0] == 0


def test_cancel_on_next_payment_day_belongs_to_next_month():
    m, _ = build([row("E2", 20160101, 20160131), row("E2", 20160131, 20160302),
                  row("E2", 20160131, 20160131, cancel=1)])
    e = user(m, "E2")
    assert e.cancel[0] == 0 and e.eff_expire[1] == pd.Timestamp("2016-01-31")


def test_free_partial_full_and_since_offer():
    m, _ = build([row("F", 20160101, 20160131, paid=0), row("F", 20160131, 20160302, paid=99),
                  row("F", 20160302, 20160401), row("F", 20160401, 20160501), row("F", 20160501, 20160531),
                  row("F", 20160531, 20160630)])
    f = user(m, "F")
    assert list(f.action) == ["free", "partial", "full", "full", "full", "full"]
    assert list(f.since_offer) == [4, 1, 1, 2, 3, 4]


def test_paid_above_list_is_full_and_same_day_merge():
    m, stats = build([row("G", 20160101, 20160131, paid=160), row("G", 20160101, 20160201)])
    g = user(m, "G")
    assert len(g) == 1 and stats["same_day_payments_merged"] == 1
    assert g.d[0] == 0 and g.action[0] == "full"


def test_zero_price_rows_are_not_months():
    m, _ = build([row("H", 20151225, 20160101, paid=0, lst=0, days=7), row("H", 20160101, 20160131)])
    assert list(user(m, "H").t) == [1]


def test_engagement_windows_clipping_and_missing():
    m, _ = build([row("A", 20160101, 20160131), row("A", 20160125, 20160302)])  # month 2 prepaid early
    logs = pd.DataFrame({"msno": "A", "date": [20160105, 20160128, 20160131, 20160215, 20160301],
                         "total_secs": [3600, 7200, 100000, -50, 1800]})
    out, stats = add_engagement(m, logs, pd.Series({"A": pd.Timestamp("2016-03-31")}))
    a = user(out, "A")
    # month 1 window [Jan 1, Jan 31): Jan 5 + Jan 28 = 3 h; month 2 window [Jan 31, Mar 2): 86400 + 0 + 1800 s
    assert a.hours[0] == pytest.approx(3.0)
    assert a.hours[1] == pytest.approx((86400 + 1800) / 3600)
    assert stats["log_days_clipped_high"] == 1 and stats["log_days_clipped_low"] == 1
    out, _ = add_engagement(m, logs, pd.Series({"A": pd.Timestamp("2016-02-15")}))
    assert np.isnan(user(out, "A").hours[1])


def test_levels_and_eng_prev():
    p = pd.DataFrame({"msno": ["A"] * 3 + ["B"] * 3, "t": [1, 2, 3] * 2,
                      "hours": [1.0, 5.0, 9.0, 2.0, np.nan, 8.0]})
    out, cuts = add_levels(p, pd.Series(True, index=p.index))
    a, b = user(out, "A"), user(out, "B")
    assert list(a.eng) == [0, 1, 2]
    assert np.isnan(a.eng_prev[0]) and list(a.eng_prev[1:]) == [0, 1]
    assert np.isnan(b.eng_prev[2])   # month 2 engagement unknown
