import numpy as np
import pytest
from rec_future_value.data.ordinal_targets import fit_ordinal_spec, ordinal_classes


def test_zero_class_and_training_quantiles_with_open_tail():
    spec = fit_ordinal_spec([0.] * 10 + list(range(1, 31)), max_positive_bins=3,
                            min_positive_bin_samples=5)
    assert spec["train_class_counts"] == [10, 10, 10, 10]
    assert spec["thresholds"][0] == 0
    assert ordinal_classes([1000.], spec["thresholds"]).item() == 3
    assert spec["representatives"][0] == 0


def test_tied_values_reduce_bin_count_and_refit_quantiles():
    values = [0.] * 8 + [1.] * 15 + [2.] * 5 + [3.] * 5 + [4.] * 15
    spec = fit_ordinal_spec(values, max_positive_bins=4, min_positive_bin_samples=10)
    assert spec["positive_bins"] == 2
    assert min(spec["train_class_counts"][1:]) >= 10
    assert sum(spec["train_class_counts"]) == len(values)


def test_constant_positive_labels_form_one_positive_bin():
    spec = fit_ordinal_spec([0., 1., 1., 1.], max_positive_bins=5, min_positive_bin_samples=1)
    assert spec["thresholds"] == [0.]
    assert spec["train_class_counts"] == [1, 3]


def test_threshold_equality_stays_in_lower_class_and_no_float32_rounding():
    threshold = 1.00000001
    labels = [0., threshold, threshold + 1e-9]
    assert ordinal_classes(labels, [0., threshold]).tolist() == [0, 1, 2]


def test_later_extremes_do_not_refit_training_bins():
    spec = fit_ordinal_spec([0.] + list(range(1, 41)), max_positive_bins=4,
                            min_positive_bin_samples=5)
    saved = list(spec["thresholds"])
    ordinal_classes([0., 1e6], spec["thresholds"])
    assert spec["thresholds"] == saved


@pytest.mark.parametrize("values", [[0., 0.], [-1., 2.], [float("nan"), 1.]])
def test_invalid_target_distribution_rejected(values):
    with pytest.raises(ValueError):
        fit_ordinal_spec(values)


def test_ordered_head_probabilities_and_bce_gradient():
    torch = pytest.importorskip("torch")
    from rec_future_value.models.ordinal import OrderedCumulativeHead
    head = OrderedCumulativeHead(4, [0., 2., 5.], [0., 1., 3., 8.])
    features = torch.randn(3, 4, requires_grad=True)
    logits = head(features)
    survival = logits.sigmoid()
    assert torch.all(survival[:, :-1] >= survival[:, 1:])
    probabilities = head.class_probabilities(logits)
    assert torch.all(probabilities >= 0)
    assert torch.allclose(probabilities.sum(1), torch.ones(3))
    encoded = head.encode_classes(torch.tensor([0, 2, 3]))
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, encoded)
    loss.backward()
    assert torch.isfinite(features.grad).all()
    assert torch.isfinite(head.raw_gaps.grad).all()
    assert head.expected_value(logits).shape == (3,)
