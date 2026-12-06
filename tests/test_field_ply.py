"""Field representations (ExplicitGaussianField, AnchorLatentGaussianField) and standard/compressed PLY I/O invariants."""
from pathlib import Path
import tempfile

import torch

from ..core.geometry import se3_exp
from ..field import (
    AnchorLatentGaussianField,
    ExplicitGaussianField,
    export_compressed_ply,
    inspect_ply_header_stats,
    load_compressed_ply,
    load_ply_frustum_subset,
    load_standard_ply,
    merge_ply_shards,
    save_standard_ply,
    save_transforms_json,
)
from ..train.renderer import render_gaussians


def test_explicit_and_anchor_latent_fields(dev: torch.device) -> None:
    torch.manual_seed(20)
    n = 64
    m = torch.randn(n, 3, device=dev) * 0.5 + torch.tensor([0.0, 0.0, 3.0], device=dev)
    q = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=dev).expand(n, 4).clone()
    ls = torch.full((n, 3), -2.2, device=dev)
    op = torch.full((n, 1), 0.8, device=dev)
    dc = torch.randn(n, 1, 3, device=dev) * 0.4
    K = torch.tensor([[72.0, 0.0, 32.0], [0.0, 72.0, 24.0], [0.0, 0.0, 1.0]], device=dev)
    T = se3_exp(torch.tensor([0.02, -0.05, 0.01, 0.1, -0.05, 0.2], device=dev))

    ef = ExplicitGaussianField(m, q, ls, op, dc, num_views=4, init_focal=72.0, sh_degree=2, k1=-0.05, k2=0.01).to(dev)
    ef.set_view_pose_w2c(0, T)
    assert float((ef.view_pose_w2c(0) - T).abs().max().item()) < 1e-4
    ck = ef.checkpoint_payload_cpu()
    ef2 = ExplicitGaussianField(m[:4], q[:4], ls[:4], op[:4], dc[:4], num_views=4, init_focal=50.0, sh_degree=2).to(dev)
    ef2.load_checkpoint_payload(ck, dev)
    assert ef2.num_gaussians == n and float((ef2.means - ef.means).abs().max().item()) < 1e-6

    af = AnchorLatentGaussianField(m, q, ls, op, dc, num_views=4, init_focal=72.0, sh_degree=2, k_children=4, k1=-0.04, k2=0.01).to(dev)
    af.set_view_pose_w2c(0, T)
    ack = af.checkpoint_payload_cpu()
    af2 = AnchorLatentGaussianField(m[:8], q[:8], ls[:8], op[:8], dc[:8], num_views=4, init_focal=50.0, sh_degree=2, k_children=4).to(dev)
    af2.load_checkpoint_payload(ack, dev)
    assert af2.num_anchors == af.num_anchors and float((af2.anchor_means - af.anchor_means).abs().max().item()) < 1e-6
    assert float((af2.distortion - af.distortion).abs().max().item()) < 1e-6
    ef_baked = af.bake_to_explicit()
    assert ef_baked.num_gaussians == af.num_gaussians
    r_a = render_gaussians(*af.render_attributes(), T, K, 64, 48, sh_degree=2).rgb
    r_b = render_gaussians(*ef_baked.render_attributes(), T, K, 64, 48, sh_degree=2).rgb
    assert float((r_a - r_b).abs().max().item()) < 1e-5


def test_standard_frustum_shard_and_compressed_ply(dev: torch.device) -> None:
    torch.manual_seed(21)
    n = 512
    baked = {
        "means": torch.randn(n, 3) * 1.2 + torch.tensor([0.0, 0.0, 3.0]),
        "quats": torch.nn.functional.normalize(torch.randn(n, 4), dim=-1),
        "log_scales": torch.full((n, 3), -2.3),
        "opacity_logits": torch.randn(n, 1),
        "sh_dc": torch.randn(n, 1, 3) * 0.5,
        "sh_rest": torch.randn(n, 15, 3) * 0.1,
    }
    with tempfile.TemporaryDirectory() as td:
        p1 = save_standard_ply(Path(td) / "s1.ply", {k: v[:256] for k, v in baked.items()})
        p2 = save_standard_ply(Path(td) / "s2.ply", {k: v[256:] for k, v in baked.items()})
        pm, tot = merge_ply_shards([p1, p2], Path(td) / "merged.ply")
        assert tot == n
        loaded = load_standard_ply(pm, device=dev)
        assert float((loaded["means"].cpu() - baked["means"]).abs().max().item()) < 1e-5
        assert float((loaded["sh_rest"].cpu() - baked["sh_rest"]).abs().max().item()) < 1e-5

        stats = inspect_ply_header_stats(pm)
        assert stats["num_gaussians"] == n and stats["all_finite"] and stats["sh_rest_bands"] == 15

        K = torch.tensor([[120.0, 0.0, 64.0], [0.0, 120.0, 48.0], [0.0, 0.0, 1.0]])
        sub = load_ply_frustum_subset(pm, torch.eye(4), K, 128, 96, device=dev)
        assert 0 < sub["means"].size(0) <= n and sub["total_ply_gaussians"] == n

        for deg in (0, 1, 3):
            cp = Path(td) / f"scene_sh{deg}.compressed.ply"
            meta = export_compressed_ply(pm, cp, chunk_size=256, sh_degree=deg)
            assert meta["compression_ratio"] > 3.0 and meta["sh_degree"] == deg
            dec = load_compressed_ply(cp, device=dev)
            assert dec["means"].size(0) == n
            nn_err = float(torch.cdist(dec["means"].cpu(), baked["means"]).min(dim=1).values.max().item())
            assert nn_err < 0.05, f"compressed PLY quantization error too high: {nn_err}"

        tf_p = save_transforms_json(Path(td) / "transforms.json", [torch.eye(4)], K, ["0.png"], [True], 128, 96, k1=-0.08, k2=0.02)
        txt = tf_p.read_text(encoding="utf-8")
        assert '"k1": -0.08' in txt and '"k2": 0.02' in txt


TESTS: list[tuple[str, object, bool]] = [
    ("field_explicit_and_anchor_latent", test_explicit_and_anchor_latent_fields, True),
    ("field_ply_memmap_frustum_compressed", test_standard_frustum_shard_and_compressed_ply, True),
]
