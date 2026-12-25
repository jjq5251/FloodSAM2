import torch
from torch import nn
from torch.nn import functional as F


class ARCI(nn.Module):
    """Adaptive Radiometric Contrast Interaction (ARCI) module.

    Inserted after Stage 2 of the frozen SAM2 encoder to calibrate tile-level
    SAR intensity-difference statistics and symmetrically inject positive flood
    and negative background contrast evidence into both temporal streams.
    """

    def __init__(
        self,
        in_channels: int = 288,
        proj_dim: int = 32,
        tau: float = 8.0,
        clip_bound: float = 4.0,
        eps: float = 1e-4,
    ) -> None:
        super().__init__()
        self.tau = float(tau)
        self.clip_bound = float(clip_bound)
        self.eps = float(eps)

        self.project = nn.Conv2d(in_channels, proj_dim, kernel_size=1)
        self.occupancy_head = nn.Sequential(
            nn.Conv2d(3 * proj_dim, 16, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(16, 1, kernel_size=1),
        )
        self.update_conv = nn.Sequential(
            nn.Conv2d(3 * proj_dim + 2, proj_dim, kernel_size=1),
            nn.GELU(),
        )
        self.output_project = nn.Conv2d(proj_dim, in_channels, kernel_size=1)
        nn.init.zeros_(self.output_project.weight)
        nn.init.zeros_(self.output_project.bias)

    @staticmethod
    def _to_scalar_sar(x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=1, keepdim=True) if x.shape[1] > 1 else x

    def _moments(self, diff: torch.Tensor, weight: torch.Tensor):
        support = weight.sum(dim=(-2, -1), keepdim=True)
        denom = support + self.eps
        mean = (weight * diff).sum(dim=(-2, -1), keepdim=True) / denom
        var = (weight * (diff - mean).square()).sum(dim=(-2, -1), keepdim=True) / denom
        return support, mean, var

    @torch.no_grad()
    def compute_evidence(
        self,
        sar_pre: torch.Tensor,
        sar_post: torch.Tensor,
        occ_logits: torch.Tensor,
        target_hw: tuple[int, int],
    ) -> torch.Tensor:
        with torch.autocast(sar_pre.device.type, enabled=False):
            i1 = self._to_scalar_sar(sar_pre.float())
            i2 = self._to_scalar_sar(sar_post.float())
            raw_diff = (i2 - i1) * 0.5
            # 3x3 median filter suppresses speckle before pooling to Stage-2 resolution
            windows = (
                F.pad(raw_diff, (1, 1, 1, 1), mode="replicate")
                .unfold(2, 3, 1)
                .unfold(3, 3, 1)
            )
            diff_med = windows.flatten(-2).median(dim=-1).values
            d = F.adaptive_avg_pool2d(diff_med, target_hw)

            q = occ_logits.float().sigmoid().detach()
            sf, mf, vf = self._moments(d, q.square())
            sb, mb, vb = self._moments(d, (1.0 - q).square())

            m = 0.5 * (mf + mb)
            c = mf - mb
            v = vf + vb + self.eps
            rho = (
                (sf / (sf + self.tau))
                * (sb / (sb + self.tau))
                * (c.square() / (c.square() + v))
            )
            e = rho * (c * (d - m) / v).clamp(-self.clip_bound, self.clip_bound)
            return torch.cat((e.relu(), (-e).relu()), dim=1)

    def forward(
        self,
        feat_pre: torch.Tensor,
        feat_post: torch.Tensor,
        sar_pre: torch.Tensor,
        sar_post: torch.Tensor,
    ):
        z1 = self.project(feat_pre)
        z2 = self.project(feat_post)
        occ_logits = self.occupancy_head(torch.cat((z1, z2, (z2 - z1).abs()), dim=1))
        evidence = self.compute_evidence(
            sar_pre, sar_post, occ_logits, target_hw=feat_pre.shape[-2:]
        ).to(z1.dtype)

        def _residual(src: torch.Tensor, other: torch.Tensor) -> torch.Tensor:
            delta = src - other
            x = torch.cat((src, delta, delta.abs(), evidence), dim=1)
            return self.output_project(self.update_conv(x))

        out_pre = feat_pre + _residual(z1, z2)
        out_post = feat_post + _residual(z2, z1)
        return out_pre, out_post, occ_logits
