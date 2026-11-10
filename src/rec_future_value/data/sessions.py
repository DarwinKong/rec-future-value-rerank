"""Session boundaries are an explicit request-gap convention, not observed app exits."""
import numpy as np
import pandas as pd


def coverage_window(dates):
    dates = pd.DatetimeIndex(pd.to_datetime(sorted(set(dates))))
    if not len(dates) or (len(dates) > 1 and not
                         ((dates[1:] - dates[:-1]) == pd.Timedelta(days=1)).all()):
        raise ValueError("Candidate inputs must cover complete contiguous dates")
    start = dates[0].tz_localize("Asia/Shanghai")
    end = (dates[-1] + pd.Timedelta(days=1)).tz_localize("Asia/Shanghai")
    return int(start.timestamp() * 1000), int(end.timestamp() * 1000)


def assign_sessions(requests, start_ms, end_ms, gap_minutes=30, fractions=(.7, .85)):
    if gap_minutes <= 0 or not np.isfinite(gap_minutes):
        raise ValueError("Session gap must be finite and positive")
    if not 0 < fractions[0] < fractions[1] < 1 or end_ms <= start_ms:
        raise ValueError("Invalid split fractions or window")
    q = requests.sort_values(["user_id", "request_timestamp_ms", "request_id"]).copy()
    if not q.request_id.is_unique or q.empty:
        raise ValueError("Expected nonempty, unique request IDs")
    if not q.request_timestamp_ms.between(start_ms, end_ms, inclusive="left").all():
        raise ValueError("Request lies outside declared complete window")
    gap_ms = int(gap_minutes * 60000)
    delta = q.groupby("user_id").request_timestamp_ms.diff()
    q["session_id"] = (delta.isna() | (delta > gap_ms)).cumsum().map(lambda n: f"s{n:08d}")
    q["step"] = q.groupby("session_id").cumcount() + 1
    ties = q.duplicated(["user_id", "request_timestamp_ms"], keep=False)
    cuts = [start_ms + round((end_ms - start_ms) * f) for f in fractions]
    sessions = []
    for sid, g in q.groupby("session_id", sort=False):
        first, last = int(g.request_timestamp_ms.min()), int(g.request_timestamp_ms.max())
        left, right = first - gap_ms < start_ms, last + gap_ms >= end_ms
        ambiguous = bool(ties.loc[g.index].any())
        split = "purged"
        for name, a, b in zip(("train", "validation", "test"),
                              (start_ms, *cuts), (*cuts, end_ms)):
            if first >= a and last + gap_ms < b:
                split = name
                break
        complete = not right and not ambiguous
        reasons = [name for name, flag in [
            ("left_window_censored", left), ("right_window_censored", right),
            ("ambiguous_request_time_order", ambiguous),
            ("crosses_split_or_confirmation_boundary", split == "purged" and not right),
        ] if flag]
        sessions.append(dict(session_id=sid, user_id=int(g.user_id.iloc[0]),
            session_start_ms=first, session_last_request_ms=last,
            end_confirmation_by_gap_ms=last + gap_ms, observed_session_requests=len(g),
            left_window_censored=left, right_window_censored=right,
            ambiguous_request_time_order=ambiguous, label_complete=complete,
            split=split, usable_for_model=complete and not left and split != "purged",
            exclusion_reasons="|".join(reasons)))
    summary = pd.DataFrame(sessions)
    q = q.merge(summary.drop(columns="user_id"), on="session_id", validate="many_to_one")
    return q, summary, cuts
