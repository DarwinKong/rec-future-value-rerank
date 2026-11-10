"""Fit ordered outcome bins using training targets only. No torch dependency."""
import numpy as np


def validate_thresholds(thresholds):
    values = np.asarray(thresholds, dtype=float)
    if values.ndim != 1 or len(values) < 1 or not np.isfinite(values).all():
        raise ValueError("Ordinal thresholds must be a finite nonempty vector")
    if values[0] != 0 or (np.diff(values) <= 0).any():
        raise ValueError("Nonnegative returns require first threshold 0 and increasing values")
    return values


def validate_targets(targets):
    values = np.asarray(targets, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Expected nonempty finite nonnegative training targets")
    return values


def ordinal_classes(targets, thresholds):
    return np.searchsorted(validate_thresholds(thresholds), np.asarray(targets, float), side="left")


def fit_representatives(targets, thresholds):
    """Training-only bin means; empty bins use explicit midpoint/tail fallbacks."""
    thresholds = validate_thresholds(thresholds)
    values = validate_targets(targets)
    classes = ordinal_classes(values, thresholds)
    fallback = [0.] + ((thresholds[:-1] + thresholds[1:]) / 2).tolist()
    tail_gap = thresholds[-1] - thresholds[-2] if len(thresholds) > 1 else 1.
    fallback += [float(thresholds[-1] + tail_gap)]
    representatives = [float(values[classes == k].mean()) if (classes == k).any() else fallback[k]
                       for k in range(len(thresholds) + 1)]
    return representatives, np.bincount(classes, minlength=len(representatives)).tolist()


def fit_ordinal_spec(targets, max_positive_bins=5, min_positive_bin_samples=20):
    values = validate_targets(targets)
    if (not isinstance(max_positive_bins, int) or max_positive_bins < 1 or
            not isinstance(min_positive_bin_samples, int) or min_positive_bin_samples < 1):
        raise ValueError("Positive bin limits must be positive integers")
    positive = values[values > 0]
    if not len(positive):
        raise ValueError("Training targets are all zero; cannot learn positive return levels")
    n_bins = min(max_positive_bins, max(1, len(positive) // min_positive_bin_samples))
    quantiles = np.arange(1, n_bins) / n_bins
    internal = np.unique(np.quantile(positive, quantiles, method="linear")) if len(quantiles) else []
    thresholds = [0.] + [float(t) for t in internal if 0 < t < positive.max()]
    while len(thresholds) > 1:
        counts = np.bincount(ordinal_classes(positive, thresholds), minlength=len(thresholds) + 1)[1:]
        smallest = int(np.argmin(counts))
        if counts[smallest] >= min_positive_bin_samples:
            break
        if smallest == 0:
            remove = 1
        elif smallest == len(counts) - 1:
            remove = len(thresholds) - 1
        else:
            remove = smallest if counts[smallest - 1] <= counts[smallest + 1] else smallest + 1
        thresholds.pop(remove)
    representatives, counts = fit_representatives(values, thresholds)
    return dict(method="zero_plus_positive_quantiles", thresholds=thresholds,
        representatives=representatives, train_class_counts=counts,
        train_rows=len(values), positive_train_rows=len(positive),
        max_positive_bins=max_positive_bins, min_positive_bin_samples=min_positive_bin_samples,
        positive_bins=len(thresholds), class_count=len(thresholds) + 1,
        minimum_positive_count_met=min(counts[1:]) >= min_positive_bin_samples,
        train_target_min=float(values.min()), train_target_max=float(values.max()),
        boundary_convention="bin 0: Y=0; others (lower, upper]; last (last_threshold, infinity)",
        tail_note="Decoded point cannot exceed the largest training bin representative")
