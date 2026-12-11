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


@pytest.mark.parametrize("upgraded", [False, True])
def test_dnn_logits_and_loss_connect_all_main_branches(upgraded):
    torch.manual_seed(6)
    state = dict(vocab={name: {"a": 2, "b": 3} for name in ITEM_NAMES},
                 profiles=["age_category"], numeric=["x", "y"])
    state["vocab"]["age_category"] = {"adult": 2}
    model = FutureValueModel(state, hidden_dim=8, embedding_dim=4, attention_heads=2,
        slate_size=2, dropout=0., mlp_dims=[12, 8], ordinal_thresholds=[0., 2., 5.],
        class_representatives=[0., 1., 3., 8.],
        ordered_slate_mode="positional_self_attention" if upgraded else "relu",
        mask_item_ids=upgraded, user_lhuc=upgraded, independent_rank_head=upgraded)
    def items(n):
        return dict(ids=torch.full((2, n, len(ITEM_NAMES)), 2, dtype=torch.long),
                    duration=torch.ones(2, n), mask=torch.ones(2, n, dtype=torch.bool))
    batch = dict(profile=torch.full((2, 1), 2, dtype=torch.long), numeric=torch.randn(2, 2),
                 stage_candidate=items(3), proxy_rerank_top10=items(2))
    for kind in HISTORY_KINDS:
        batch["hist_" + kind] = items(2)
        batch["hist_" + kind].update(behavior=torch.zeros(2, 2, 8), groups=torch.zeros(2, 2, dtype=torch.long))
    logits = model(batch)
    if upgraded:
        _, ranks = model(batch, return_rank=True)
        (ranks[0] - ranks[1]).backward()
        assert model.rank_head.weight.grad is not None
        assert all(p.grad is None for key, p in model.named_parameters()
                   if not key.startswith("rank_head."))
        model.zero_grad(set_to_none=True)
        for block in [batch["stage_candidate"], batch["proxy_rerank_top10"],
                      *(batch["hist_" + kind] for kind in HISTORY_KINDS)]:
            block["ids"][:, :, :2] = 3
        updated_logits = model(batch)
        torch.testing.assert_close(updated_logits, logits)
        logits = updated_logits
    assert logits.shape == (2, 3)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits,
        model.ordinal.encode_classes(torch.tensor([0, 3])))
    loss.backward()
    trained = ["candidates.self_attention.in_proj_weight", "slate.project.0.weight",
               "histories.effective.event.0.weight", "ordinal.score.weight"]
    if upgraded:
        trained += ["slate.positions", "slate.attention.in_proj_weight", "lhuc.weight"]
        assert model.rank_head.weight.grad is None
    for name in trained:
        gradient = dict(model.named_parameters())[name].grad
        assert gradient is not None and torch.isfinite(gradient).all()


def test_normalized_ordered_slate_keeps_order_signal_below_zero():
    encoder = OrderedSlateEncoder(2, 2, mode="normalized_leaky_relu")
    with torch.no_grad():
        encoder.project[0].weight.copy_(torch.tensor([[.5, -.5, 0., 0.], [0., 0., .5, -.5]]))
        encoder.project[0].bias.fill_(-2.)
    values = torch.tensor([[[3., -1.], [-3., 1.]]], requires_grad=True)
    mask = torch.tensor([[True, True]])
    original = encoder(values, mask)
    swapped = encoder(values.flip(1), mask)
    assert (original < 0).all()
    assert not torch.allclose(original, swapped)
    original.sum().backward()
    assert encoder.project[0].weight.grad.abs().sum() > 0
    torch.testing.assert_close(encoder(values.detach(), torch.tensor([[True, False]])),
                               encoder(values.detach()[:, :1], torch.tensor([[True]])))


def test_legacy_ordered_slate_state_loads_without_new_parameters():
    legacy = OrderedSlateEncoder(8, 10)
    restored = OrderedSlateEncoder(8, 10, mode="relu")
    restored.load_state_dict(legacy.state_dict(), strict=True)
    assert set(restored.state_dict()) == {"project.0.weight", "project.0.bias"}



def test_positional_slate_respects_padding_and_changes_on_order():
    torch.manual_seed(7)
    encoder = OrderedSlateEncoder(8, 5, mode="positional_self_attention").eval()
    values = torch.randn(2, 3, 8)
    mask = torch.tensor([[True, True, False], [False, False, False]])
    with torch.inference_mode():
        original = encoder(values, mask)
        swapped = encoder(values[:, [1, 0, 2]], mask)
        padded = encoder(torch.cat([values, torch.randn(2, 2, 8)], 1),
                         torch.cat([mask, torch.zeros(2, 2, dtype=torch.bool)], 1))
    assert torch.isfinite(original).all()
    assert not torch.allclose(original[0], swapped[0])
    torch.testing.assert_close(original, padded)
