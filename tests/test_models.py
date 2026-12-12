"""Models: shapes, determinism, and the Skeleton-DML encoding contract."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from spt.config import ModelCfg  # noqa: E402
from spt.models import REGISTRY, build_model  # noqa: E402
from spt.models.skeleton_dml_resnet import skeleton_dml_encode  # noqa: E402

B, T, C = 4, 32, 6
N_CLASSES = 7


def make_batch(n_points: int, n_channels: int = C, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, T, n_points, n_channels, generator=g)


@pytest.mark.parametrize("name", sorted(REGISTRY))
@pytest.mark.parametrize("n_points", [2, 42, 75, 543])
def test_forward_shape(name, n_points):
    """Every model must accept every subset size in the grid."""
    cfg = ModelCfg(name=name, hidden=32, layers=1, dropout=0.1, n_heads=4,
                   pretrained=False)
    model = build_model(cfg, n_points=n_points, n_channels=C,
                        n_classes=N_CLASSES, n_frames=T)
    model.eval()
    with torch.no_grad():
        out = model(make_batch(n_points))
    assert out.shape == (B, N_CLASSES)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_embed_shape_and_head_compose(name):
    cfg = ModelCfg(name=name, hidden=32, layers=1, dropout=0.1, pretrained=False)
    model = build_model(cfg, n_points=42, n_channels=C, n_classes=N_CLASSES, n_frames=T)
    model.eval()
    x = make_batch(42)
    with torch.no_grad():
        emb = model.embed(x)
        logits = model.head(emb)
        direct = model(x)
    assert emb.ndim == 2 and emb.shape[0] == B
    assert torch.allclose(logits, direct, atol=1e-5), (
        "forward() must equal head(embed(x)); EER is computed on embed()"
    )


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_deterministic_given_seed(name):
    def build():
        torch.manual_seed(1234)
        cfg = ModelCfg(name=name, hidden=32, layers=1, dropout=0.1, pretrained=False)
        m = build_model(cfg, n_points=42, n_channels=C, n_classes=N_CLASSES, n_frames=T)
        m.eval()
        return m

    x = make_batch(42)
    with torch.no_grad():
        a, b = build()(x), build()(x)
    assert torch.allclose(a, b, atol=1e-6)


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_backward_produces_gradients(name):
    cfg = ModelCfg(name=name, hidden=32, layers=1, dropout=0.1, pretrained=False)
    model = build_model(cfg, n_points=42, n_channels=C, n_classes=N_CLASSES, n_frames=T)
    model.train()
    out = model(make_batch(42))
    loss = torch.nn.functional.cross_entropy(out, torch.zeros(B, dtype=torch.long))
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert grads, "no parameter received a gradient"
    assert any(g.abs().sum() > 0 for g in grads), "all gradients are zero"


def test_shared_core_capacity_is_identical_across_subset_sizes():
    """The recurrent core and classifier head must not grow with subset size.

    Total parameter count unavoidably grows with the number of keypoints -- a
    543-point subset feeds 3258 numbers per frame into the input projection and
    there is no way to consume those without weights for them. What *can* be
    held constant, and is the thing that would otherwise confound the study, is
    the capacity downstream of the input layer. If a larger subset also bought a
    deeper or wider recurrent core, differences across subsets would partly
    measure model size rather than keypoint information.

    Total counts are still recorded per run in results.csv (`n_parameters`) so
    the input-layer growth stays auditable rather than hidden.
    """
    core_counts, total_counts = {}, {}
    for n_points in (2, 42, 543):
        cfg = ModelCfg(name="bigru", hidden=64, layers=1, dropout=0.1)
        m = build_model(cfg, n_points=n_points, n_channels=C,
                        n_classes=N_CLASSES, n_frames=T)
        input_stage = set(m.project.parameters()) | set(m.input_norm.parameters())
        core_counts[n_points] = sum(
            p.numel() for p in m.parameters()
            if p.requires_grad and not any(p is q for q in input_stage)
        )
        total_counts[n_points] = m.n_parameters

    assert len(set(core_counts.values())) == 1, (
        f"core capacity varies with subset size: {core_counts}"
    )
    # And the total growth is fully explained by the input projection.
    for n_points in total_counts:
        expected_input = (n_points * C) * 64 + 64 + 2 * (n_points * C)
        assert total_counts[n_points] - core_counts[n_points] == expected_input, (
            f"unexplained parameters at n_points={n_points}"
        )


def test_unknown_model_rejected():
    with pytest.raises(ValueError, match="unknown model"):
        build_model(ModelCfg(name="nope"), n_points=10, n_channels=C,
                    n_classes=3, n_frames=T)


# ------------------------------------------------------- Skeleton-DML encoding
def test_skeleton_dml_output_shape():
    """(B,T,P,C) -> (B, 3, P, 2*floor(T/3)), per the reference implementation."""
    x = make_batch(42)
    img = skeleton_dml_encode(x)
    assert img.shape == (B, 3, 42, 2 * (T // 3))


@pytest.mark.parametrize("t", [3, 9, 31, 32, 33, 60])
def test_skeleton_dml_truncates_to_multiple_of_three(t):
    x = torch.randn(2, t, 10, 3)
    img = skeleton_dml_encode(x)
    assert img.shape == (2, 3, 10, 2 * (t // 3))


def test_skeleton_dml_uses_only_x_and_y():
    """The reference discards z; changing channel 2 must not change the image."""
    x = make_batch(20)
    a = skeleton_dml_encode(x)
    x2 = x.clone()
    x2[..., 2] += 99.0          # z
    x2[..., 3:] += 99.0         # velocity channels
    b = skeleton_dml_encode(x2)
    assert torch.allclose(a, b), "encoding must depend only on channels 0 and 1"


def test_skeleton_dml_groups_three_consecutive_frames_into_channels():
    """Frame t lands in channel t%3 of column t//3 of the x block."""
    x = torch.zeros(1, 6, 2, 3)
    for t in range(6):
        x[0, t, :, 0] = t  # x channel encodes the frame index
    img = skeleton_dml_encode(x)          # (1, 3, 2, 4)
    xs = img[0, :, 0, :2]                 # x block, first landmark, 2 columns
    assert xs[:, 0].tolist() == [0.0, 1.0, 2.0]
    assert xs[:, 1].tolist() == [3.0, 4.0, 5.0]


def test_skeleton_dml_too_few_frames_raises():
    with pytest.raises(ValueError, match="at least 3 frames"):
        skeleton_dml_encode(torch.randn(1, 2, 5, 3))
