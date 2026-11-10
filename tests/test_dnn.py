import pytest
pytest.importorskip("torch")
import torch
from rec_future_value.models.encoders import (CandidateSetEncoder, HistoryPoolingEncoder,
                                             OrderedSlateEncoder)
from rec_future_value.models.future_value import FutureValueModel
from rec_future_value.data.dataset import ITEM_NAMES, HISTORY_KINDS


def test_candidate_permutations_and_padding_do_not_change_set_encoding():
    torch.manual_seed(4)
    encoder = CandidateSetEncoder(8, heads=2, dropout=0.).eval()
    values = torch.randn(2, 4, 8)
    mask = torch.tensor([[True, True, True, False], [False, False, False, False]])
    perm = [2, 0, 3, 1]
    with torch.no_grad():
        original = encoder(values, mask)
        reordered = encoder(values[:, perm], mask[:, perm])
        padded = encoder(torch.cat([values, torch.randn(2, 3, 8)], 1),
                         torch.cat([mask, torch.zeros(2, 3, dtype=torch.bool)], 1))
    assert torch.allclose(original, reordered, atol=1e-6)
    assert torch.allclose(original, padded, atol=1e-6)
    assert torch.isfinite(original).all()
    assert torch.equal(original[1], torch.zeros(8))


def test_history_sum_is_masked_permutation_invariant_and_retains_multiplicity():
    torch.manual_seed(5)
    encoder = HistoryPoolingEncoder(8, pooling="sum").eval()
    values = torch.randn(1, 2, 8)
    history = dict(mask=torch.tensor([[True, False]]), behavior=torch.zeros(1, 2, 8))
    with torch.no_grad():
        single = encoder(values, history)
        doubled_values = values[:, :1].repeat(1, 2, 1)
        doubled_history = dict(mask=torch.ones(1, 2, dtype=torch.bool), behavior=torch.zeros(1, 2, 8))
        doubled = encoder(doubled_values, doubled_history)
    assert torch.allclose(doubled, 2 * single)
    assert torch.allclose(encoder(values.flip(1), {k: v.flip(1) for k, v in history.items()}), single)


def test_ordered_slate_preserves_position_identity():
    encoder = OrderedSlateEncoder(2, 2)
    # Select slot 0 explicitly so this checks the architecture without a random-weight assumption.
    with torch.no_grad():
        encoder.project[0].weight.zero_()
        encoder.project[0].bias.zero_()
        encoder.project[0].weight[0, 0] = 1
    values = torch.tensor([[[1., 0.], [3., 0.]]])
    mask = torch.ones(1, 2, dtype=torch.bool)
    assert encoder(values, mask)[0, 0] == 1
    assert encoder(values.flip(1), mask)[0, 0] == 3


def test_dnn_logits_and_loss_connect_all_main_branches():
    torch.manual_seed(6)
    state = dict(vocab={name: {"a": 2, "b": 3} for name in ITEM_NAMES},
                 profiles=["age_category"], numeric=["x", "y"])
    state["vocab"]["age_category"] = {"adult": 2}
    model = FutureValueModel(state, hidden_dim=8, embedding_dim=4, attention_heads=2,
        slate_size=2, dropout=0., mlp_dims=[12, 8], ordinal_thresholds=[0., 2., 5.],
        class_representatives=[0., 1., 3., 8.])
    def items(n):
        return dict(ids=torch.full((2, n, len(ITEM_NAMES)), 2, dtype=torch.long),
                    duration=torch.ones(2, n), mask=torch.ones(2, n, dtype=torch.bool))
    batch = dict(profile=torch.full((2, 1), 2, dtype=torch.long), numeric=torch.randn(2, 2),
                 stage_candidate=items(3), proxy_rerank_top10=items(2))
    for kind in HISTORY_KINDS:
        batch["hist_" + kind] = items(2)
        batch["hist_" + kind].update(behavior=torch.zeros(2, 2, 8), groups=torch.zeros(2, 2, dtype=torch.long))
    logits = model(batch)
    assert logits.shape == (2, 3)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits,
        model.ordinal.encode_classes(torch.tensor([0, 3])))
    loss.backward()
    for name in ["candidates.self_attention.in_proj_weight", "slate.project.0.weight",
                 "histories.effective.event.0.weight", "ordinal.score.weight"]:
        gradient = dict(model.named_parameters())[name].grad
        assert gradient is not None and torch.isfinite(gradient).all()
