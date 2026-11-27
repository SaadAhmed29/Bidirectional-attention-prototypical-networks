import pytest
import torch

from biattn_protonet.models.backbone import Conv4
from biattn_protonet.models.protonet import ProtoNet, parameter_breakdown, squared_euclidean
from biattn_protonet.models.query_attention import QueryAttention
from biattn_protonet.models.support_attention import SupportAttention

D = 1600


def _randomize(module: torch.nn.Module, seed: int = 0) -> None:
    """Give every parameter (including the zero-initialised ones) random non-zero values."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in module.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.05)
        if hasattr(module, "gamma"):
            module.gamma.fill_(0.7)


def test_backbone_outputs_1600_dims_for_84x84():
    enc = Conv4()
    assert enc(torch.randn(3, 3, 84, 84)).shape == (3, 1600)
    assert enc.output_dim(84) == 1600
    assert sum(p.numel() for p in enc.parameters()) == 113_088


def test_squared_euclidean_matches_definition():
    x, y = torch.randn(7, 11), torch.randn(4, 11)
    ref = torch.stack([torch.stack([((a - b) ** 2).sum() for b in y]) for a in x])
    assert torch.allclose(squared_euclidean(x, y), ref, atol=1e-5)


@pytest.mark.parametrize("flags", [dict(support_attn=True), dict(query_attn=True),
                                   dict(support_attn=True, query_attn=True)])
@pytest.mark.parametrize("n_way,k_shot", [(5, 1), (5, 5), (20, 5)])
def test_zero_init_attention_matches_baseline(flags, n_way, k_shot):
    torch.manual_seed(0)
    support, query = torch.randn(n_way * k_shot, 3, 84, 84), torch.randn(n_way * 3, 3, 84, 84)
    base, model = ProtoNet(init_seed=3).eval(), ProtoNet(init_seed=3, **flags).eval()
    for (n1, p1), (n2, p2) in zip(base.encoder.named_parameters(), model.encoder.named_parameters()):
        assert n1 == n2 and torch.equal(p1, p2)  # identical backbone initialisation
    with torch.no_grad():
        lb, _ = base(support, query, n_way, k_shot)
        lm, _ = model(support, query, n_way, k_shot)
    if flags.get("support_attn") and k_shot > 1:
        # uniform softmax weights vs. mean: equal up to float rounding
        assert torch.allclose(lb, lm, rtol=1e-6, atol=1e-4)
    else:
        assert torch.equal(lb, lm)


def test_support_attention_is_identity_at_one_shot():
    attn = SupportAttention(D)
    _randomize(attn)
    z = torch.randn(30, 1, D)
    protos, alpha = attn(z)
    assert torch.equal(alpha, torch.ones(30, 1))
    assert torch.equal(protos, z[:, 0])


def test_support_attention_starts_uniform_and_learns():
    attn = SupportAttention(D)
    z = torch.randn(5, 5, D)
    protos, alpha = attn(z)
    assert torch.allclose(alpha, torch.full((5, 5), 0.2))
    assert torch.allclose(protos, z.mean(1), atol=1e-5)
    protos.pow(2).sum().backward()
    assert attn.fc2.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("n_way", [5, 30])
@pytest.mark.parametrize("heads", [1, 4])
def test_query_attention_any_way_and_class_permutation_invariant(n_way, heads):
    attn = QueryAttention(D, 64, heads)
    _randomize(attn)
    q, protos = torch.randn(n_way * 15, D), torch.randn(n_way, D)
    refined, a = attn(q, protos)
    assert refined.shape == q.shape and a.shape == (n_way * 15, n_way)
    assert torch.allclose(a.sum(-1), torch.ones(n_way * 15), atol=1e-5)
    assert not torch.allclose(refined, q)  # non-trivial once gamma != 0
    perm = torch.randperm(n_way)
    refined_p, a_p = attn(q, protos[perm])
    assert torch.allclose(refined, refined_p, atol=1e-4)
    assert torch.allclose(a[:, perm], a_p, atol=1e-6)
    logits = -squared_euclidean(refined, protos)
    logits_p = -squared_euclidean(refined_p, protos[perm])
    assert torch.allclose(logits[:, perm], logits_p, rtol=1e-5, atol=1e-2)


def test_query_attention_zero_gamma_is_identity_and_gamma_gets_gradient():
    attn = QueryAttention(D)
    q, protos = torch.randn(10, D), torch.randn(5, D)
    refined, _ = attn(q, protos)
    assert torch.equal(refined, q)
    refined.sum().backward()
    assert attn.gamma.grad is not None and attn.gamma.grad.abs() > 0


@pytest.mark.parametrize("flags", [dict(), dict(query_attn=True), dict(support_attn=True, query_attn=True)])
def test_query_predictions_do_not_depend_on_other_queries(flags):
    torch.manual_seed(1)
    model = ProtoNet(**flags).eval()
    if model.query_attn is not None:
        _randomize(model.query_attn)
    if model.support_attn is not None:
        _randomize(model.support_attn, seed=1)
    support, query = torch.randn(25, 3, 84, 84), torch.randn(20, 3, 84, 84)
    with torch.no_grad():
        full, _ = model(support, query, 5, 5)
        for keep in ([0], [3, 7, 19], list(range(10, 20))):
            part, _ = model(support, query[keep], 5, 5)
            assert torch.allclose(full[keep], part, rtol=1e-5, atol=1e-3)


def test_parameter_counts():
    counts = {name: parameter_breakdown(ProtoNet(**flags)) for name, flags in {
        "baseline": {}, "support_attn": {"support_attn": True}, "query_attn": {"query_attn": True},
        "both": {"support_attn": True, "query_attn": True}}.items()}
    assert counts["baseline"]["total"] == 113_088
    assert counts["support_attn"]["support_attn"] == 1600 * 64 + 64 + 64 + 1
    assert counts["query_attn"]["query_attn"] == 2 * 1600 * 64 + 1
    assert counts["both"]["total"] == 113_088 + 102_529 + 204_801
