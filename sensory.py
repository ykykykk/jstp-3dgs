"""Self-supervised JSTP visual sensory encoder with V9 variance-anchored EMA JEPA and ScopeHead."""
from contextlib import nullcontext
import copy
from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .hardware import AutoComputeProfile, make_adam
from .v9_primitives import ScopeHead


class _ResBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(min(8, out_c), out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(min(8, out_c), out_c)
        self.skip = (
            nn.Identity()
            if (stride == 1 and in_c == out_c)
            else nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False)
        )

    def forward(self, x: Tensor) -> Tensor:
        h = F.silu(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return F.silu(h + self.skip(x))


class _SensoryBackbone(nn.Module):
    """Multi-scale FPN producing stride-2 fine features, stride-4 context features, and global descriptor."""

    def __init__(self, feat_dim: int = 48):
        super().__init__()
        c1 = max(24, feat_dim // 2)
        c2 = feat_dim
        c3 = feat_dim + 16
        c4 = feat_dim + 32

        self.stem = nn.Sequential(
            nn.Conv2d(3, c1, 3, stride=2, padding=1, bias=False),  # stride 2
            nn.GroupNorm(min(8, c1), c1),
            nn.SiLU(),
            _ResBlock(c1, c1, stride=1),
        )
        self.stage2 = _ResBlock(c1, c2, stride=2)   # stride 4
        self.stage3 = _ResBlock(c2, c3, stride=2)   # stride 8
        self.stage4 = _ResBlock(c3, c4, stride=2)   # stride 16

        # FPN lateral & fusion projections
        self.lat4 = nn.Conv2d(c4, feat_dim, 1)
        self.lat3 = nn.Conv2d(c3, feat_dim, 1)
        self.lat2 = nn.Conv2d(c2, feat_dim, 1)
        self.fuse4 = nn.Conv2d(feat_dim, feat_dim, 3, padding=1)

        self.lat1 = nn.Conv2d(c1, feat_dim // 2, 1)
        self.fuse2 = nn.Conv2d(feat_dim + feat_dim // 2, feat_dim, 3, padding=1)
        self.global_proj = nn.Linear(c4 * 2, feat_dim)

    def forward(self, img_bchw: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Returns (f4_raw [B, D, H/4, W/4], f2_raw [B, D, H/2, W/2], g_desc [B, D], raw_var_feat)."""
        f1 = self.stem(img_bchw)     # stride 2
        f2 = self.stage2(f1)         # stride 4
        f3 = self.stage3(f2)         # stride 8
        f4 = self.stage4(f3)         # stride 16

        p4 = self.lat4(f4)
        p3 = self.lat3(f3) + F.interpolate(p4, size=f3.shape[-2:], mode="bilinear", align_corners=False)
        p2 = self.lat2(f2) + F.interpolate(p3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        out4 = self.fuse4(p2)

        p1 = torch.cat(
            (self.lat1(f1), F.interpolate(out4, size=f1.shape[-2:], mode="bilinear", align_corners=False)),
            dim=1,
        )
        out2 = self.fuse2(p1)

        g_pool = torch.cat((f4.mean(dim=(-2, -1)), f4.amax(dim=(-2, -1))), dim=-1)
        g_desc = F.normalize(self.global_proj(g_pool), dim=-1)
        return out4, out2, g_desc, out4


def _random_homography_grid(
    batch: int,
    h: int,
    w: int,
    max_deg: float,
    device: torch.device,
    gen: torch.Generator,
) -> tuple[Tensor, Tensor, Tensor]:
    """Generate random projective warps mapping target norm coords [-1,1] to source norm coords [-1,1]."""
    # Compute on CPU with deterministic generator, then move to device
    ang = (torch.rand(batch, generator=gen) * 2.0 - 1.0) * math.radians(max_deg)
    # Mix 25% wider rotations so large roll/orbit transitions are covered
    wide = torch.rand(batch, generator=gen) < 0.25
    ang = torch.where(wide, ang * 1.8, ang)
    scale = 0.65 + 0.80 * torch.rand(batch, generator=gen)
    zoom_wide = torch.rand(batch, generator=gen) < 0.30
    scale = torch.where(zoom_wide, 0.50 + 1.25 * torch.rand(batch, generator=gen), scale)
    tx = (torch.rand(batch, generator=gen) * 2.0 - 1.0) * 0.14
    ty = (torch.rand(batch, generator=gen) * 2.0 - 1.0) * 0.14
    px = (torch.rand(batch, generator=gen) * 2.0 - 1.0) * 0.12
    py = (torch.rand(batch, generator=gen) * 2.0 - 1.0) * 0.12

    ca, sa = torch.cos(ang), torch.sin(ang)
    H = torch.zeros((batch, 3, 3), dtype=torch.float32)
    H[:, 0, 0] = scale * ca
    H[:, 0, 1] = -scale * sa
    H[:, 0, 2] = tx
    H[:, 1, 0] = scale * sa
    H[:, 1, 1] = scale * ca
    H[:, 1, 2] = ty
    H[:, 2, 0] = px
    H[:, 2, 1] = py
    H[:, 2, 2] = 1.0
    H = H.to(device)
    H_inv = torch.linalg.inv(H)  # maps target coords -> source coords for grid_sample

    ys = torch.linspace(-1.0, 1.0, h, device=device)
    xs = torch.linspace(-1.0, 1.0, w, device=device)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    ones = torch.ones_like(gx)
    grid_t = torch.stack((gx, gy, ones), dim=-1).reshape(1, h * w, 3).expand(batch, -1, -1)
    src_h = torch.bmm(grid_t, H_inv.transpose(-1, -2))
    w_coord = src_h[..., 2:3]
    valid = (w_coord.abs().squeeze(-1) > 0.2)
    src_xy = (src_h[..., :2] / torch.where(valid.unsqueeze(-1), w_coord, torch.ones_like(w_coord)))
    valid = valid & (src_xy[..., 0].abs() <= 0.94) & (src_xy[..., 1].abs() <= 0.94)
    return src_xy.view(batch, h, w, 2), valid.view(batch, h, w), H


def _photometric_jitter(img: Tensor, gen: torch.Generator) -> Tensor:
    b = img.size(0)
    dev = img.device
    gain = (0.82 + 0.36 * torch.rand((b, 3, 1, 1), generator=gen)).to(dev)
    bias = (-0.08 + 0.16 * torch.rand((b, 1, 1, 1), generator=gen)).to(dev)
    gamma = (0.85 + 0.30 * torch.rand((b, 1, 1, 1), generator=gen)).to(dev)
    out = (img.clamp(1e-4, 1.0) ** gamma) * gain + bias
    return out.clamp(0.0, 1.0)


def _compute_sensory_hw(w: int, h: int, max_side: int) -> tuple[int, int]:
    """Cap sensory backbone resolution at max_side (multiples of 16 when downscaled)."""
    if max_side <= 0 or max(w, h) <= max_side:
        return h, w
    scale = float(max_side) / float(max(w, h))
    cap16 = max(32, (max_side // 16) * 16)
    sh = max(32, min(cap16, int(round((h * scale) / 16.0)) * 16))
    sw = max(32, min(cap16, int(round((w * scale) / 16.0)) * 16))
    return sh, sw


def _sensory_fetch_scale(w: int, h: int, max_side: int) -> str:
    """Pick the cheapest pre-downsampled store tier that still meets max_side."""
    if max_side <= 0 or max(w, h) <= max_side:
        return "full"
    if min(w // 4, h // 4) >= 32 and max(w // 4, h // 4) >= max_side:
        return "quarter"
    if min(w // 2, h // 2) >= 32 and max(w // 2, h // 2) >= max_side:
        return "half"
    return "full"


@dataclass
class EncodedView:
    feat4: Tensor | None   # [D, H4, W4] L2-normalized (None in compact mode)
    feat2: Tensor | None   # [D, H2, W2] L2-normalized (None in compact mode)
    scope4: Tensor | None  # [H4, W4] in (0, 1) (None in compact mode)
    desc: Tensor           # [D] global L2-normalized descriptor
    kpts_xy: Tensor        # [K, 2] pixel coordinates in full image (x, y)
    kpts_feat: Tensor      # [K, D] L2-normalized feature at kpts (float32 or float16)
    kpts_scope: Tensor     # [K] matchability weights
    kpts_xy_lo: Tensor | None = None
    kpts_feat_lo: Tensor | None = None
    kpts_scope_lo: Tensor | None = None
    sift_xy: Tensor | None = None
    sift_desc: Tensor | None = None
    sift_score: Tensor | None = None
    sift_global: Tensor | None = None


class JSTPSensoryEncoder(nn.Module):
    """Pure native JSTP viewpoint-transition sensory encoder (zero external weights)."""

    def __init__(self, feat_dim: int = 48, ema_decay: float = 0.99):
        super().__init__()
        self.feat_dim = feat_dim
        self.ema_decay = ema_decay
        self.online_enc = _SensoryBackbone(feat_dim)
        self.target_enc = copy.deepcopy(self.online_enc)
        for p in self.target_enc.parameters():
            p.requires_grad_(False)
        self.scope_head = ScopeHead(feat_dim)

    @torch.no_grad()
    def update_ema(self) -> None:
        m = self.ema_decay
        for po, pt in zip(self.online_enc.parameters(), self.target_enc.parameters(), strict=True):
            pt.data.mul_(m).add_(po.data, alpha=1.0 - m)

    def _extract_scale_kpts_batch(
        self,
        x_bchw: Tensor,
        orig_w: int,
        orig_h: int,
        max_keypoints: int,
        *,
        amp_dtype: torch.dtype | None = None,
    ) -> list[tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]]:
        b = x_bchw.size(0)
        dev = x_bchw.device
        use_amp = (dev.type == "cuda") and (amp_dtype in (torch.float16, torch.bfloat16))
        amp_ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if use_amp else nullcontext()
        with amp_ctx:
            f4_raw, f2_raw, g_desc_raw, _ = self.online_enc(x_bchw)
            h4, w4 = f4_raw.shape[2], f4_raw.shape[3]
            s_logits = self.scope_head(f4_raw.permute(0, 2, 3, 1).reshape(-1, f4_raw.size(1))).view(b, h4, w4)

        f4_raw = f4_raw.float()
        f2_raw = f2_raw.float()
        g_desc = F.normalize(g_desc_raw.float(), dim=-1)
        f4 = F.normalize(f4_raw, dim=1)
        f2 = F.normalize(f2_raw, dim=1)
        s_logits = s_logits.float()

        gx = (x_bchw[:, :, :, 1:] - x_bchw[:, :, :, :-1]).abs().mean(dim=1, keepdim=True)
        gy = (x_bchw[:, :, 1:, :] - x_bchw[:, :, :-1, :]).abs().mean(dim=1, keepdim=True)
        tex = F.interpolate(
            F.pad(gx, (0, 1, 0, 0)) + F.pad(gy, (0, 0, 0, 1)),
            size=(h4, w4),
            mode="area",
        )[:, 0]
        tex_mean = tex.mean(dim=(-2, -1), keepdim=True) + 1e-4
        scope_map = torch.sigmoid(s_logits) * (0.35 + 0.65 * (tex / tex_mean).clamp(0.0, 2.0)).clamp(0.0, 1.0)

        nms_max = F.max_pool2d(scope_map.unsqueeze(1), kernel_size=3, stride=1, padding=1)[:, 0]
        is_peak = scope_map >= (nms_max - 1e-6)
        border = torch.zeros((h4, w4), dtype=torch.bool, device=dev)
        if h4 > 2 and w4 > 2:
            border[1:-1, 1:-1] = True
        else:
            border.fill_(True)
        cand_mask = is_peak & border.unsqueeze(0)
        cand_cnt = cand_mask.sum(dim=(-2, -1)).view(b, 1, 1)
        cand_mask = torch.where(cand_cnt < 64, border.unsqueeze(0).expand_as(cand_mask), cand_mask)

        neg_inf = scope_map.new_full((), -1.0)
        score_flat = torch.where(cand_mask, scope_map, neg_inf).reshape(b, h4 * w4)
        k_max = min(max_keypoints, int(border.sum().item())) if border.any() else 0

        if k_max > 0:
            top_scores, flat_idx = torch.topk(score_flat, k=k_max, dim=-1)  # [B, K]
            ys = flat_idx // w4
            xs = flat_idx % w4
            offs = torch.tensor([-1, 0, 1], device=dev, dtype=torch.long)
            oy_l, ox_l = torch.meshgrid(offs, offs, indexing="ij")
            oy_9 = oy_l.reshape(1, 1, 9)
            ox_9 = ox_l.reshape(1, 1, 9)
            gy_loc = (ys.unsqueeze(-1) + oy_9).clamp(0, h4 - 1)
            gx_loc = (xs.unsqueeze(-1) + ox_9).clamp(0, w4 - 1)
            b_idx = torch.arange(b, device=dev, dtype=torch.long).view(b, 1, 1)
            patch_s = scope_map[b_idx, gy_loc, gx_loc]
            w_s = F.softmax(patch_s * 12.0, dim=-1)
            dx_sub = (w_s * ox_9.float()).sum(dim=-1)
            dy_sub = (w_s * oy_9.float()).sum(dim=-1)
            xf = xs.float() + dx_sub
            yf = ys.float() + dy_sub

            scale_x = float(orig_w) / float(w4)
            scale_y = float(orig_h) / float(h4)
            kx = (xf + 0.5) * scale_x
            ky = (yf + 0.5) * scale_y
            kpts_xy_all = torch.stack((kx, ky), dim=-1)  # [B, K, 2]
            grid_x = (2.0 * xf / max(1, w4 - 1)) - 1.0
            grid_y = (2.0 * yf / max(1, h4 - 1)) - 1.0
            grid_k = torch.stack((grid_x, grid_y), dim=-1).unsqueeze(1)  # [B, 1, K, 2]
            kpts_feat_all = F.normalize(
                F.grid_sample(f4, grid_k, mode="bilinear", align_corners=True)[:, :, 0, :].transpose(1, 2),
                dim=-1,
            ).contiguous()  # [B, K, D]
        else:
            top_scores = torch.zeros((b, 0), device=dev, dtype=torch.float32)
            kpts_xy_all = torch.zeros((b, 0, 2), device=dev, dtype=torch.float32)
            kpts_feat_all = torch.zeros((b, 0, f4.size(1)), device=dev, dtype=torch.float32)

        results: list[tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]] = []
        valid_counts = (top_scores >= 0.0).sum(dim=-1).tolist() if k_max > 0 else [0] * b
        for bi in range(b):
            vc = int(valid_counts[bi])
            if vc <= 0:
                kxy = torch.zeros((0, 2), device=dev, dtype=torch.float32)
                kf = torch.zeros((0, f4.size(1)), device=dev, dtype=torch.float32)
                ks = torch.zeros(0, device=dev, dtype=torch.float32)
            elif vc == k_max:
                kxy = kpts_xy_all[bi]
                kf = kpts_feat_all[bi]
                ks = top_scores[bi]
            else:
                v_mask = top_scores[bi] >= 0.0
                kxy = kpts_xy_all[bi][v_mask]
                kf = kpts_feat_all[bi][v_mask]
                ks = top_scores[bi][v_mask]
            results.append((f4[bi], f2[bi], scope_map[bi], g_desc[bi], kxy, kf, ks))
        return results

    def _extract_scale_kpts(self, xi: Tensor, orig_w: int, orig_h: int, max_keypoints: int):
        return self._extract_scale_kpts_batch(xi, orig_w, orig_h, max_keypoints)[0]

    def encode_images(
        self,
        images_or_tensor,
        *,
        max_keypoints: int = 768,
        compact: bool = False,
        batch_size: int = 8,
        max_sensory_side: int = 512,
        profile: AutoComputeProfile | None = None,
    ) -> list[EncodedView]:
        """Extract dense features or compact fp16 CPU keypoints for [N, H, W, 3] tensors or streaming stores."""
        self.eval()
        dev = next(self.online_enc.parameters()).device
        is_store = hasattr(images_or_tensor, "sample_rgb_batch")
        if is_store:
            n = len(images_or_tensor)
            w = images_or_tensor.width
            h = images_or_tensor.height
        else:
            n, h, w, _ = images_or_tensor.shape

        sh, sw = _compute_sensory_hw(w, h, max_sensory_side)
        fetch_scale = _sensory_fetch_scale(w, h, max_sensory_side)
        eff_bs = max(1, int(profile.encode_batch_size)) if profile is not None else max(1, int(batch_size))
        amp_dtype = (
            profile.amp_dtype
            if (profile is not None and profile.use_amp)
            else (torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else None)
        )

        views: list[EncodedView] = []
        with torch.no_grad():
            bs = eff_bs if (is_store or dev.type == "cuda") else n
            for i0 in range(0, n, bs):
                i1 = min(n, i0 + bs)
                if is_store:
                    xb = images_or_tensor.sample_rgb_batch(list(range(i0, i1)), scale=fetch_scale, device=dev)
                    x_chunk = xb.permute(0, 3, 1, 2).float()
                else:
                    x_chunk = images_or_tensor[i0:i1].permute(0, 3, 1, 2).float().to(dev)
                if (x_chunk.shape[2], x_chunk.shape[3]) != (sh, sw):
                    x_chunk = F.interpolate(x_chunk, size=(sh, sw), mode="area")

                res_hi = self._extract_scale_kpts_batch(x_chunk, w, h, max_keypoints, amp_dtype=amp_dtype)
                res_lo = None
                if min(sh, sw) >= 96:
                    xi_lo = F.interpolate(x_chunk, scale_factor=0.55, mode="area", recompute_scale_factor=False)
                    res_lo = self._extract_scale_kpts_batch(
                        xi_lo, w, h, max(64, max_keypoints // 2), amp_dtype=amp_dtype
                    )

                for j in range(x_chunk.size(0)):
                    f4, f2, scope_map, desc, kpts_xy, kpts_feat, k_scores = res_hi[j]
                    k_xy_lo = k_feat_lo = k_scope_lo = None
                    if res_lo is not None:
                        _, _, _, _, k_xy_lo, k_feat_lo, k_scope_lo = res_lo[j]

                    if compact:
                        views.append(
                            EncodedView(
                                feat4=None,
                                feat2=None,
                                scope4=None,
                                desc=desc.detach().cpu().float(),
                                kpts_xy=kpts_xy.detach().cpu().float(),
                                kpts_feat=kpts_feat.detach().cpu().to(torch.float16),
                                kpts_scope=k_scores.detach().cpu().to(torch.float16),
                                kpts_xy_lo=None if k_xy_lo is None else k_xy_lo.detach().cpu().float(),
                                kpts_feat_lo=None if k_feat_lo is None else k_feat_lo.detach().cpu().to(torch.float16),
                                kpts_scope_lo=None if k_scope_lo is None else k_scope_lo.detach().cpu().to(torch.float16),
                            )
                        )
                    else:
                        views.append(
                            EncodedView(
                                feat4=f4,
                                feat2=f2,
                                scope4=scope_map,
                                desc=desc,
                                kpts_xy=kpts_xy,
                                kpts_feat=kpts_feat,
                                kpts_scope=k_scores,
                                kpts_xy_lo=k_xy_lo,
                                kpts_feat_lo=k_feat_lo,
                                kpts_scope_lo=k_scope_lo,
                            )
                        )
        return views

    def fit_self_supervised(
        self,
        images_or_tensor,
        *,
        steps: int = 80,
        batch_size: int = 6,
        lr: float = 1.5e-3,
        warp_max_deg: float = 28.0,
        seed: int = 42,
        max_sensory_side: int = 512,
        profile: AutoComputeProfile | None = None,
    ) -> dict[str, float]:
        """Train dense viewpoint-transition features & ScopeHead purely from image warps (zero 3D GT)."""
        is_store = hasattr(images_or_tensor, "sample_rgb_batch")
        if is_store:
            n_imgs = len(images_or_tensor)
            h = images_or_tensor.height
            w = images_or_tensor.width
            dev = next(self.online_enc.parameters()).device
            x_all = None
        else:
            n_imgs, h, w, _ = images_or_tensor.shape
            dev = images_or_tensor.device
            x_all = images_or_tensor.permute(0, 3, 1, 2).float()

        sh, sw = _compute_sensory_hw(w, h, max_sensory_side)
        fetch_scale = _sensory_fetch_scale(w, h, max_sensory_side)
        if x_all is not None and (h, w) != (sh, sw):
            x_all = F.interpolate(x_all, size=(sh, sw), mode="area")

        gen = torch.Generator(device="cpu").manual_seed(seed)
        gen_dev = torch.Generator(device=dev).manual_seed(seed) if dev.type == "cuda" else gen
        eff_batch = max(batch_size, profile.sensory_batch_size) if profile is not None else batch_size
        use_fused = profile.use_fused_adam if profile is not None else (dev.type == "cuda")
        amp_dtype = (
            profile.amp_dtype
            if (profile is not None and profile.use_amp)
            else (torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32)
        )
        use_amp = (dev.type == "cuda") and (amp_dtype in (torch.float16, torch.bfloat16))
        scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

        params = list(self.online_enc.parameters()) + list(self.scope_head.parameters())
        opt = make_adam(params, lr=lr, weight_decay=1e-4, use_fused=use_fused, adamw=True)

        first_loss = None
        last_loss = 0.0
        last_pos_sim = 0.0
        last_neg_sim = 0.0
        use_stride2 = (sh * sw) > 80_000

        for step in range(1, steps + 1):
            self.train()
            b = min(eff_batch, n_imgs)
            idx_cpu = torch.randint(0, n_imgs, (b,), generator=gen)
            idx = idx_cpu.to(dev)
            if is_store:
                img_a = images_or_tensor.sample_rgb_batch(idx_cpu.tolist(), scale=fetch_scale, device=dev).permute(0, 3, 1, 2).float()
                if (img_a.shape[2], img_a.shape[3]) != (sh, sw):
                    img_a = F.interpolate(img_a, size=(sh, sw), mode="area")
            else:
                img_a = x_all[idx]

            grid_b2a, valid_b, H_a2b = _random_homography_grid(b, sh, sw, warp_max_deg, dev, gen)
            img_b_raw = F.grid_sample(img_a, grid_b2a, mode="bilinear", padding_mode="reflection", align_corners=True)
            img_a_aug = _photometric_jitter(img_a, gen)
            img_b_aug = _photometric_jitter(img_b_raw, gen)

            with (torch.amp.autocast("cuda", dtype=amp_dtype) if use_amp else nullcontext()):
                f4_a_raw, f2_a_raw, g_a_raw, _ = self.online_enc(img_a_aug)
                with torch.no_grad():
                    f4_b_tgt_raw, f2_b_tgt_raw, g_b_tgt_raw, _ = self.target_enc(img_b_aug)

            f4_a_raw = f4_a_raw.float()
            f2_a_raw = f2_a_raw.float()
            g_a = F.normalize(g_a_raw.float(), dim=-1)
            f4_b_tgt_raw = f4_b_tgt_raw.float()
            f2_b_tgt_raw = f2_b_tgt_raw.float()
            g_b_tgt = F.normalize(g_b_tgt_raw.float(), dim=-1)

            # Train global view descriptor g_desc alongside local features (cosine align + deduped batch InfoNCE)
            loss_global = (1.0 - (g_a * g_b_tgt).sum(dim=-1)).mean()
            if b >= 2:
                sim_g = (g_a @ g_b_tgt.t()) / 0.1
                dup_g = (idx.unsqueeze(1) == idx.unsqueeze(0)) & (~torch.eye(b, dtype=torch.bool, device=dev))
                sim_g_m = sim_g.masked_fill(dup_g, -1e4)
                g_labels = torch.arange(b, device=dev)
                loss_global = loss_global + 0.25 * 0.5 * (
                    F.cross_entropy(sim_g_m, g_labels) + F.cross_entropy(sim_g_m.t(), g_labels)
                )

            # Variance-anchoring regularization on raw features (V9 JEPAWorldHead anti-collapse)
            std_a = (f4_a_raw.var(dim=(0, 2, 3), unbiased=False) + 1e-6).sqrt()
            var_reg = F.relu(1.0 - std_a).mean()

            f4_a = F.normalize(f4_a_raw, dim=1)
            f4_b_tgt = F.normalize(f4_b_tgt_raw, dim=1)
            f2_a = F.normalize(f2_a_raw, dim=1)
            f2_b_tgt = F.normalize(f2_b_tgt_raw, dim=1)

            # Image texture energy at B pixels to focus contrastive sampling on non-flat points
            gx = (img_b_raw[:, :, :, 1:] - img_b_raw[:, :, :, :-1]).abs().mean(dim=1)
            gy = (img_b_raw[:, :, 1:, :] - img_b_raw[:, :, :-1, :]).abs().mean(dim=1)
            tex_b = F.pad(gx, (0, 1, 0, 0)) + F.pad(gy, (0, 0, 0, 1))

            # Sample P_s valid pixels in B and map them back to exact normalized coordinates in A
            p_samples = 96
            loss_jepa = img_a.new_zeros(())
            loss_fine = img_a.new_zeros(())
            loss_scope = img_a.new_zeros(())
            all_fa: list[Tensor] = []
            all_fb: list[Tensor] = []
            all_bi: list[Tensor] = []
            all_ca: list[Tensor] = []
            pos_sims = []
            neg_sims = []
            valid_b_cnt = 0

            for bi in range(b):
                v_mask = valid_b[bi, ::2, ::2] if use_stride2 else valid_b[bi]
                ys_v, xs_v = v_mask.nonzero(as_tuple=True)
                if len(ys_v) < 32:
                    continue
                valid_b_cnt += 1
                ys_px = ys_v * 2 if use_stride2 else ys_v
                xs_px = xs_v * 2 if use_stride2 else xs_v
                t_vals = tex_b[bi, ys_px, xs_px] + 0.02
                take = min(p_samples, len(ys_px))
                if dev.type == "cuda":
                    probs = t_vals / t_vals.sum()
                    pick = torch.multinomial(probs, take, replacement=False, generator=gen_dev)
                else:
                    probs = (t_vals / t_vals.sum()).cpu()
                    pick = torch.multinomial(probs, take, replacement=False, generator=gen).to(dev)
                yb, xb = ys_px[pick], xs_px[pick]

                norm_xb = (2.0 * xb.float() / max(1, sw - 1)) - 1.0
                norm_yb = (2.0 * yb.float() / max(1, sh - 1)) - 1.0
                coords_b = torch.stack((norm_xb, norm_yb), dim=-1).view(1, 1, take, 2)
                coords_a = grid_b2a[bi, yb, xb].view(1, 1, take, 2)

                fa_pts = F.grid_sample(f4_a[bi : bi + 1], coords_a, mode="bilinear", align_corners=True)[0, :, 0, :].t()
                fb_pts = F.grid_sample(f4_b_tgt[bi : bi + 1], coords_b, mode="bilinear", align_corners=True)[0, :, 0, :].t()
                fa_pts = F.normalize(fa_pts, dim=-1)
                fb_pts = F.normalize(fb_pts, dim=-1)

                fa2_pts = F.normalize(
                    F.grid_sample(f2_a[bi : bi + 1], coords_a, mode="bilinear", align_corners=True)[0, :, 0, :].t(),
                    dim=-1,
                )
                fb2_pts = F.normalize(
                    F.grid_sample(f2_b_tgt[bi : bi + 1], coords_b, mode="bilinear", align_corners=True)[0, :, 0, :].t(),
                    dim=-1,
                )

                pos_cos4 = (fa_pts * fb_pts).sum(dim=-1)
                pos_cos2 = (fa2_pts * fb2_pts).sum(dim=-1)
                loss_jepa = loss_jepa + (1.0 - pos_cos4).mean() + 0.5 * F.smooth_l1_loss(fa_pts, fb_pts, beta=0.3)
                loss_fine = loss_fine + (1.0 - pos_cos2).mean()

                ca_flat = coords_a.view(take, 2)
                all_fa.append(fa_pts)
                all_fb.append(fb_pts)
                all_bi.append(torch.full((take,), bi, device=dev, dtype=torch.long))
                all_ca.append(ca_flat)

                with torch.no_grad():
                    dist_a = torch.cdist(ca_flat, ca_flat)
                    raw_cos = fa_pts @ fb_pts.t()
                    raw_cos_neg = raw_cos.masked_fill(dist_a < 0.10, -1.0)
                    hard_neg = raw_cos_neg.max(dim=-1).values
                    margin = pos_cos4 - hard_neg
                    tex_n = (tex_b[bi, yb, xb] / (tex_b[bi].mean() + 1e-4)).clamp(0.0, 2.0) / 2.0
                    scope_tgt = (torch.sigmoid(6.0 * (margin - 0.15)) * (0.25 + 0.75 * tex_n)).clamp(0.0, 1.0)
                    pos_sims.append(float(pos_cos4.mean().item()))
                    neg_sims.append(float(hard_neg.mean().item()))

                fa_raw_pts = F.grid_sample(f4_a_raw[bi : bi + 1], coords_a, mode="bilinear", align_corners=True)[0, :, 0, :].t()
                s_pred_logits = self.scope_head(fa_raw_pts)
                loss_scope = loss_scope + F.binary_cross_entropy_with_logits(s_pred_logits, scope_tgt)

            if valid_b_cnt == 0:
                continue

            cat_fa = torch.cat(all_fa, dim=0)
            cat_fb = torch.cat(all_fb, dim=0)
            cat_bi = torch.cat(all_bi, dim=0)
            cat_ca = torch.cat(all_ca, dim=0)
            m_tot = cat_fa.size(0)
            sim_full = (cat_fa @ cat_fb.t()) / 0.055
            same_bi = cat_bi.unsqueeze(1) == cat_bi.unsqueeze(0)
            dist_full = torch.cdist(cat_ca, cat_ca)
            same_spot = same_bi & (dist_full < 0.08) & (~torch.eye(m_tot, dtype=torch.bool, device=dev))
            sim_masked = sim_full.masked_fill(same_spot, -1e4)
            labels_m = torch.arange(m_tot, device=dev)
            loss_nce = 0.5 * (
                F.cross_entropy(sim_masked, labels_m) + F.cross_entropy(sim_masked.t(), labels_m)
            )

            denom = float(valid_b_cnt)
            total_loss = (
                loss_nce
                + 0.5 * (loss_jepa / denom)
                + 0.4 * (loss_fine / denom)
                + 0.3 * (loss_scope / denom)
                + 0.25 * loss_global
                + 0.05 * var_reg
            )
            opt.zero_grad(set_to_none=True)
            if scaler.is_enabled():
                scaler.scale(total_loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 2.0)
                scaler.step(opt)
                scaler.update()
            else:
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 2.0)
                opt.step()
            self.update_ema()

            l_val = float(total_loss.detach().item())
            if first_loss is None:
                first_loss = l_val
            last_loss = l_val
            if pos_sims:
                last_pos_sim = sum(pos_sims) / len(pos_sims)
                last_neg_sim = sum(neg_sims) / len(neg_sims)

        return {
            "first_loss": round(float(first_loss or 0.0), 4),
            "final_loss": round(last_loss, 4),
            "pos_cos": round(last_pos_sim, 4),
            "hard_neg_cos": round(last_neg_sim, 4),
        }


@torch.no_grad()
def _match_kpt_sets(
    fa: Tensor,
    xa: Tensor,
    sa: Tensor,
    fb: Tensor,
    xb: Tensor,
    sb: Tensor,
    *,
    max_matches: int,
    min_score: float,
) -> tuple[Tensor, Tensor, Tensor, float]:
    """K-invariant bidirectional mutual-NN matching with local distinctiveness margin."""
    dev = fa.device
    fa_f = fa.float()
    fb_f = fb.float().to(dev)
    sa_f = sa.float().to(dev)
    sb_f = sb.float().to(dev)
    xa_f = xa.float().to(dev)
    xb_f = xb.float().to(dev)
    if fa_f.size(0) < 8 or fb_f.size(0) < 8:
        return (
            torch.zeros((0, 2), device=dev),
            torch.zeros((0, 2), device=dev),
            torch.zeros(0, device=dev),
            0.0,
        )

    cos_mat = fa_f @ fb_f.t()  # [Ka, Kb]
    best_b_for_a = cos_mat.argmax(dim=1)
    best_a_for_b = cos_mat.argmax(dim=0)
    idx_a = torch.arange(fa_f.size(0), device=dev)
    mutual = best_a_for_b[best_b_for_a] == idx_a
    if not mutual.any():
        return (
            torch.zeros((0, 2), device=dev),
            torch.zeros((0, 2), device=dev),
            torch.zeros(0, device=dev),
            0.0,
        )

    ma = idx_a[mutual]
    mb = best_b_for_a[mutual]
    cos_raw = cos_mat[ma, mb]
    if fb_f.size(0) >= 2 and fa_f.size(0) >= 2:
        top2_a = cos_mat[ma].topk(2, dim=-1).values
        top2_b = cos_mat[:, mb].topk(2, dim=0).values
        margin = torch.minimum(cos_raw - top2_a[:, 1], cos_raw - top2_b[1, :])
    else:
        margin = torch.zeros_like(cos_raw)

    good = (cos_raw > 0.36) & (margin > 0.003)
    if int(good.sum().item()) < 24:
        good = cos_raw > 0.32
    ma, mb, cos_raw, margin = ma[good], mb[good], cos_raw[good], margin[good]
    if len(ma) == 0:
        return (
            torch.zeros((0, 2), device=dev),
            torch.zeros((0, 2), device=dev),
            torch.zeros(0, device=dev),
            0.0,
        )
    scores = cos_raw * (0.5 + 0.5 * (sa_f[ma] * sb_f[mb]).sqrt()) + 0.5 * margin
    scores = scores.clamp_min(min_score * 0.25)

    k_take = min(max_matches, len(ma))
    top_idx = torch.topk(scores, k=k_take).indices
    pts_a = xa_f[ma[top_idx]].clone()
    pts_b = xb_f[mb[top_idx]].clone()
    out_w = scores[top_idx]
    return pts_a, pts_b, out_w, float(out_w.sum().item())


@torch.no_grad()
def match_pair_reciprocal(
    view_a: EncodedView,
    view_b: EncodedView,
    width: int,
    height: int,
    *,
    max_matches: int = 320,
    min_score: float = 0.08,
) -> tuple[Tensor, Tensor, Tensor]:
    """K-invariant cross-scale bidirectional mutual-NN matching with stride-2 local sub-pixel refinement."""
    pts_a, pts_b, out_w, w_sum = _match_kpt_sets(
        view_a.kpts_feat,
        view_a.kpts_xy,
        view_a.kpts_scope,
        view_b.kpts_feat,
        view_b.kpts_xy,
        view_b.kpts_scope,
        max_matches=max_matches,
        min_score=min_score,
    )
    same_scale = True

    if (
        len(pts_a) < 72
        and view_a.kpts_feat_lo is not None
        and view_b.kpts_feat_lo is not None
        and view_a.kpts_xy_lo is not None
        and view_b.kpts_xy_lo is not None
        and view_a.kpts_scope_lo is not None
        and view_b.kpts_scope_lo is not None
    ):
        cand_a_lo = _match_kpt_sets(
            view_a.kpts_feat_lo,
            view_a.kpts_xy_lo,
            view_a.kpts_scope_lo,
            view_b.kpts_feat,
            view_b.kpts_xy,
            view_b.kpts_scope,
            max_matches=max_matches,
            min_score=min_score,
        )
        cand_b_lo = _match_kpt_sets(
            view_a.kpts_feat,
            view_a.kpts_xy,
            view_a.kpts_scope,
            view_b.kpts_feat_lo,
            view_b.kpts_xy_lo,
            view_b.kpts_scope_lo,
            max_matches=max_matches,
            min_score=min_score,
        )
        for ca, cb, cw, cs in (cand_a_lo, cand_b_lo):
            if len(ca) >= 12 and cs > w_sum * 1.15:
                pts_a, pts_b, out_w, w_sum = ca, cb, cw, cs
                same_scale = False

    if len(pts_a) == 0:
        return pts_a, pts_b, out_w

    if not same_scale or view_a.feat2 is None or view_b.feat2 is None:
        return pts_a, pts_b, out_w

    dev = pts_a.device
    k_take = len(pts_a)

    # Local 3x3 fine refinement on stride-2 feature map around matched coordinates
    f2a = view_a.feat2  # [D, H2, W2]
    f2b = view_b.feat2
    d, h2, w2 = f2a.shape
    sx2 = float(w2) / float(width)
    sy2 = float(h2) / float(height)

    # Query center vector in f2a and search 5x5 grid in f2b
    xa_n = (2.0 * pts_a[:, 0] / max(1, width - 1)) - 1.0
    ya_n = (2.0 * pts_a[:, 1] / max(1, height - 1)) - 1.0
    grid_a = torch.stack((xa_n, ya_n), dim=-1).view(1, 1, k_take, 2)
    q2 = F.normalize(
        F.grid_sample(f2a.unsqueeze(0), grid_a, mode="bilinear", align_corners=True)[0, :, 0, :].t(),
        dim=-1,
    )  # [K, D]

    # 5x5 offset grid in stride-2 pixels (-2..2)
    offs = torch.arange(-2, 3, device=dev, dtype=torch.float32)
    oy, ox = torch.meshgrid(offs, offs, indexing="ij")
    ox = ox.reshape(1, 25)
    oy = oy.reshape(1, 25)
    xb2 = (pts_b[:, 0:1] * sx2 - 0.5) + ox
    yb2 = (pts_b[:, 1:2] * sy2 - 0.5) + oy
    xb_n = (2.0 * xb2 / max(1, w2 - 1)) - 1.0
    yb_n = (2.0 * yb2 / max(1, h2 - 1)) - 1.0
    grid_b = torch.stack((xb_n, yb_n), dim=-1).view(1, k_take, 25, 2)
    cand_b = F.normalize(
        F.grid_sample(f2b.unsqueeze(0), grid_b, mode="bilinear", align_corners=True)[0].permute(1, 2, 0),
        dim=-1,
    )  # [K, 25, D]

    sim2 = (cand_b * q2.unsqueeze(1)).sum(dim=-1)  # [K, 25]
    # Sub-pixel soft-argmax over top-weighted window
    w_loc = F.softmax(sim2 * 18.0, dim=-1)
    dx_f2 = (w_loc * ox).sum(dim=-1)
    dy_f2 = (w_loc * oy).sum(dim=-1)
    pts_b_ref = torch.stack(
        (
            (pts_b[:, 0] + dx_f2 / sx2).clamp(0.0, float(width - 1)),
            (pts_b[:, 1] + dy_f2 / sy2).clamp(0.0, float(height - 1)),
        ),
        dim=-1,
    )
    return pts_a, pts_b_ref, out_w


@torch.no_grad()
def _refine_matches_stride2(view_a: EncodedView, view_b: EncodedView, pts_a: Tensor, pts_b: Tensor, out_w: Tensor, width: int, height: int) -> tuple[Tensor, Tensor, Tensor]:
    if len(pts_a) == 0 or view_a.feat2 is None or view_b.feat2 is None:
        return pts_a, pts_b, out_w
    dev = pts_a.device
    k_take = len(pts_a)
    f2a = view_a.feat2
    f2b = view_b.feat2
    _, h2, w2 = f2a.shape
    sx2 = float(w2) / float(width)
    sy2 = float(h2) / float(height)
    xa_n = (2.0 * pts_a[:, 0] / max(1, width - 1)) - 1.0
    ya_n = (2.0 * pts_a[:, 1] / max(1, height - 1)) - 1.0
    grid_a = torch.stack((xa_n, ya_n), dim=-1).view(1, 1, k_take, 2)
    q2 = F.normalize(
        F.grid_sample(f2a.unsqueeze(0), grid_a, mode="bilinear", align_corners=True)[0, :, 0, :].t(),
        dim=-1,
    )
    offs = torch.arange(-2, 3, device=dev, dtype=torch.float32)
    oy, ox = torch.meshgrid(offs, offs, indexing="ij")
    ox = ox.reshape(1, 25)
    oy = oy.reshape(1, 25)
    xb2 = (pts_b[:, 0:1] * sx2 - 0.5) + ox
    yb2 = (pts_b[:, 1:2] * sy2 - 0.5) + oy
    xb_n = (2.0 * xb2 / max(1, w2 - 1)) - 1.0
    yb_n = (2.0 * yb2 / max(1, h2 - 1)) - 1.0
    grid_b = torch.stack((xb_n, yb_n), dim=-1).view(1, k_take, 25, 2)
    cand_b = F.normalize(
        F.grid_sample(f2b.unsqueeze(0), grid_b, mode="bilinear", align_corners=True)[0].permute(1, 2, 0),
        dim=-1,
    )
    sim2 = (cand_b * q2.unsqueeze(1)).sum(dim=-1)
    w_loc = F.softmax(sim2 * 18.0, dim=-1)
    dx_f2 = (w_loc * ox).sum(dim=-1)
    dy_f2 = (w_loc * oy).sum(dim=-1)
    pts_b_ref = torch.stack(
        (
            (pts_b[:, 0] + dx_f2 / sx2).clamp(0.0, float(width - 1)),
            (pts_b[:, 1] + dy_f2 / sy2).clamp(0.0, float(height - 1)),
        ),
        dim=-1,
    )
    return pts_a, pts_b_ref, out_w


@torch.no_grad()
def match_pairs_batch_gpu(
    encoded: list[EncodedView],
    pairs: list[tuple[int, int]],
    width: int,
    height: int,
    *,
    dev: torch.device,
    max_matches: int = 320,
    min_score: float = 0.08,
    batch_size: int = 128,
) -> dict[tuple[int, int], tuple[Tensor, Tensor, Tensor]]:
    """Batched GPU mutual-NN keypoint matching across many image pairs at once."""
    if not pairs:
        return {}
    v = len(encoded)
    d = encoded[0].desc.numel() if v > 0 else 48
    k_max = max((ev.kpts_xy.size(0) for ev in encoded), default=0)
    if k_max < 8:
        return {}

    xy_pad = torch.zeros((v, k_max, 2), device=dev, dtype=torch.float32)
    feat_pad = torch.zeros((v, k_max, d), device=dev, dtype=torch.float32)
    sc_pad = torch.zeros((v, k_max), device=dev, dtype=torch.float32)
    val_pad = torch.zeros((v, k_max), device=dev, dtype=torch.bool)
    k_cnts = [0] * v
    for vi, ev in enumerate(encoded):
        k = ev.kpts_xy.size(0)
        k_cnts[vi] = k
        if k > 0:
            xy_pad[vi, :k] = ev.kpts_xy.to(dev, dtype=torch.float32)
            feat_pad[vi, :k] = ev.kpts_feat.to(dev, dtype=torch.float32)
            sc_pad[vi, :k] = ev.kpts_scope.to(dev, dtype=torch.float32)
            val_pad[vi, :k] = True

    eff_bs = max(1, min(batch_size, 32 if (dev.type != "cuda" and k_max > 256) else batch_size))
    out: dict[tuple[int, int], tuple[Tensor, Tensor, Tensor]] = {}
    idx_k = torch.arange(k_max, device=dev, dtype=torch.long)

    for s0 in range(0, len(pairs), eff_bs):
        chunk = pairs[s0 : s0 + eff_bs]
        b = len(chunk)
        ia = torch.tensor([p[0] for p in chunk], device=dev, dtype=torch.long)
        jb = torch.tensor([p[1] for p in chunk], device=dev, dtype=torch.long)

        fa = feat_pad[ia]  # [B, K, D]
        fb = feat_pad[jb]
        va = val_pad[ia]
        vb = val_pad[jb]
        cos_mat = torch.bmm(fa, fb.transpose(1, 2))  # [B, K, K]
        valid_pair = va.unsqueeze(2) & vb.unsqueeze(1)
        cos_m = torch.where(valid_pair, cos_mat, cos_mat.new_full((), -2.0))

        best_b_for_a = cos_m.argmax(dim=2)  # [B, K]
        best_a_for_b = cos_m.argmax(dim=1)  # [B, K]
        best_cos = cos_m.gather(2, best_b_for_a.unsqueeze(-1)).squeeze(-1)
        mutual = va & (best_a_for_b.gather(1, best_b_for_a) == idx_k.unsqueeze(0)) & (best_cos > 0.32)

        for pi, (vi, vj) in enumerate(chunk):
            ka, kb = k_cnts[vi], k_cnts[vj]
            if ka < 8 or kb < 8:
                continue
            m_mask = mutual[pi, :ka]
            if not m_mask.any():
                pts_a = torch.zeros((0, 2), device=dev)
                pts_b = torch.zeros((0, 2), device=dev)
                out_w = torch.zeros(0, device=dev)
                w_sum = 0.0
            else:
                ma = m_mask.nonzero(as_tuple=False).squeeze(-1)
                mb = best_b_for_a[pi, ma]
                cm = cos_mat[pi, :ka, :kb]
                cos_raw = cm[ma, mb]
                if ka >= 2 and kb >= 2:
                    top2_a = cm[ma].topk(2, dim=-1).values
                    top2_b = cm[:, mb].topk(2, dim=0).values
                    margin = torch.minimum(cos_raw - top2_a[:, 1], cos_raw - top2_b[1, :])
                else:
                    margin = torch.zeros_like(cos_raw)

                good = (cos_raw > 0.36) & (margin > 0.003)
                if int(good.sum().item()) < 24:
                    good = cos_raw > 0.32
                ma, mb, cos_raw, margin = ma[good], mb[good], cos_raw[good], margin[good]
                if len(ma) == 0:
                    pts_a = torch.zeros((0, 2), device=dev)
                    pts_b = torch.zeros((0, 2), device=dev)
                    out_w = torch.zeros(0, device=dev)
                    w_sum = 0.0
                else:
                    scores = cos_raw * (0.5 + 0.5 * (sc_pad[vi, ma] * sc_pad[vj, mb]).sqrt()) + 0.5 * margin
                    scores = scores.clamp_min(min_score * 0.25)
                    k_take = min(max_matches, len(ma))
                    top_idx = torch.topk(scores, k=k_take).indices
                    pts_a = xy_pad[vi, ma[top_idx]].clone()
                    pts_b = xy_pad[vj, mb[top_idx]].clone()
                    out_w = scores[top_idx]
                    w_sum = float(out_w.sum().item())

            same_scale = True
            eva, evb = encoded[vi], encoded[vj]
            if (
                len(pts_a) < 72
                and eva.kpts_feat_lo is not None
                and evb.kpts_feat_lo is not None
                and eva.kpts_xy_lo is not None
                and evb.kpts_xy_lo is not None
                and eva.kpts_scope_lo is not None
                and evb.kpts_scope_lo is not None
            ):
                cand_a_lo = _match_kpt_sets(
                    eva.kpts_feat_lo.to(dev),
                    eva.kpts_xy_lo.to(dev),
                    eva.kpts_scope_lo.to(dev),
                    feat_pad[vj, :kb],
                    xy_pad[vj, :kb],
                    sc_pad[vj, :kb],
                    max_matches=max_matches,
                    min_score=min_score,
                )
                cand_b_lo = _match_kpt_sets(
                    feat_pad[vi, :ka],
                    xy_pad[vi, :ka],
                    sc_pad[vi, :ka],
                    evb.kpts_feat_lo.to(dev),
                    evb.kpts_xy_lo.to(dev),
                    evb.kpts_scope_lo.to(dev),
                    max_matches=max_matches,
                    min_score=min_score,
                )
                for ca, cb, cw, cs in (cand_a_lo, cand_b_lo):
                    if len(ca) >= 12 and cs > w_sum * 1.15:
                        pts_a, pts_b, out_w, w_sum = ca, cb, cw, cs
                        same_scale = False

            if len(pts_a) > 0:
                if same_scale:
                    pts_a, pts_b, out_w = _refine_matches_stride2(eva, evb, pts_a, pts_b, out_w, width, height)
                out[(vi, vj)] = (pts_a, pts_b, out_w)

    return out
