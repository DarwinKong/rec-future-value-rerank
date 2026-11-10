import pytest
pytest.importorskip("torch")
import torch
from rec_future_value.models.encoders import HistoryEncoder


@pytest.mark.parametrize("sequential", [False, True])
def test_within_group_permutation_does_not_invent_behavior_order(sequential):
    torch.manual_seed(7)
    encoder = HistoryEncoder(8, sequential).eval()
    values = torch.randn(1, 4, 8)
    history = dict(mask=torch.tensor([[True, True, True, True]]),
                   groups=torch.tensor([[0, 0, 1, 1]]), behavior=torch.randn(1, 4, 8))
    order = [1, 0, 3, 2]
    shuffled = {k: v[:, order] for k, v in history.items()}
    with torch.no_grad():
        original = encoder(values, history)
        other = encoder(values[:, order], shuffled)
    assert torch.allclose(original, other, atol=1e-6)


def test_empty_history_produces_zero_not_a_learned_padding_event():
    for sequential in [False, True]:
        encoder = HistoryEncoder(8, sequential).eval()
        history = dict(mask=torch.tensor([[False]]), groups=torch.tensor([[0]]),
                       behavior=torch.zeros(1, 1, 8))
        with torch.no_grad():
            output = encoder(torch.zeros(1, 1, 8), history)
        assert torch.equal(output, torch.zeros_like(output))
