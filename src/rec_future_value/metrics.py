"""Prediction metrics. No list-policy lift or counterfactual interpretation."""
import numpy as np
import pandas as pd


def regression_metrics(y, prediction, metadata):
    y, prediction = np.asarray(y, float), np.asarray(prediction, float)
    if not len(y) or not np.isfinite(y).all() or not np.isfinite(prediction).all():
        raise ValueError("Metrics need nonempty finite targets and predictions")
    error = prediction - y
    rows = pd.DataFrame(dict(session_id=metadata.session_id.to_numpy(),
        user_id=metadata.user_id.to_numpy(), ae=np.abs(error), se=error**2))
    out = dict(n=len(y), mae=float(np.abs(error).mean()), rmse=float(np.sqrt((error**2).mean())),
               mean_target=float(y.mean()), mean_prediction=float(prediction.mean()))
    for name in ["session_id", "user_id"]:
        groups = rows.groupby(name)[["ae", "se"]].mean()
        prefix = "session_macro" if name == "session_id" else "user_macro"
        out[prefix + "_mae"] = float(groups.ae.mean())
        # Average per-group RMSE, rather than root of an averaged group MSE.
        out[prefix + "_rmse"] = float(np.sqrt(groups.se).mean())
        out[prefix + "_groups"] = len(groups)
    counts = rows.session_id.value_counts()
    out["largest_session_fraction"] = float(counts.max() / len(rows))
    return out


def ordinal_metrics(y, logits, thresholds):
    """Threshold BCE and ordered class distance, separate from approximate-value metrics."""
    y, logits, thresholds = np.asarray(y, float), np.asarray(logits, float), np.asarray(thresholds, float)
    if logits.shape != (len(y), len(thresholds)) or not np.isfinite(logits).all():
        raise ValueError("Invalid ordinal logits")
    encoded = (y[:, None] > thresholds).astype(float)
    true_class = encoded.sum(1)
    predicted_class = (logits > 0).sum(1)  # Median ordinal class.
    bce = np.logaddexp(0, logits) - encoded * logits
    return dict(threshold_bce=float(bce.mean()),
                ordinal_class_mae=float(np.abs(predicted_class - true_class).mean()),
                ordinal_class_accuracy=float((predicted_class == true_class).mean()))
