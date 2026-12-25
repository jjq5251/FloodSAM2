import torch
from torch import nn
from torch.nn import functional as F


class SGSD(nn.Module):
    """SAR-Guided Structured Subpixel Decoder (SGSD) head.

    Fuses half-resolution semantic features with lossless 2x PixelUnshuffled
    single-channel SAR cues, predicts 16 joint binary label configurations for
    each 2x2 subpixel block, and recovers full-resolution log-probabilities via
    exact probabilistic marginalization and 2x PixelShuffle.
    """

    def __init__(self, in_channels: int = 256, mid_channels: int = 32, num_groups: int = 8) -> None:
        super().__init__()
        self.reduce = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=1),
            nn.GroupNorm(num_groups, mid_channels),
            nn.GELU(),
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(mid_channels + 16, mid_channels, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups, mid_channels),
            nn.GELU(),
            nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups, mid_channels),
            nn.GELU(),
        )
        self.pattern_head = nn.Conv2d(mid_channels, 16, kernel_size=1)

        codes = torch.arange(16).expand(4, 16)
        flags = ((codes >> torch.arange(4)[:, None]) & 1).bool()
        self.register_buffer("idx_fg", codes[flags].reshape(4, 8))
        self.register_buffer("idx_bg", codes[~flags].reshape(4, 8))

    @staticmethod
    def _to_scalar_sar(x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=1, keepdim=True) if x.shape[1] > 1 else x

    def marginalize(self, pattern_logits: torch.Tensor) -> torch.Tensor:
        with torch.autocast(pattern_logits.device.type, enabled=False):
            log_q = F.log_softmax(pattern_logits.float(), dim=1)

            def _marginal(indices: torch.Tensor) -> torch.Tensor:
                log_p = torch.logsumexp(log_q[:, indices], dim=2)
                return F.pixel_shuffle(log_p, 2)

            return torch.cat((_marginal(self.idx_bg), _marginal(self.idx_fg)), dim=1)

    def forward(
        self,
        feat_half: torch.Tensor,
        sar_pre: torch.Tensor,
        sar_post: torch.Tensor,
    ):
        i1 = self._to_scalar_sar(sar_pre)
        i2 = self._to_scalar_sar(sar_post)
        diff = i2 - i1
        sar_cues = F.pixel_unshuffle(torch.cat((i1, i2, diff, diff.abs()), dim=1), 2)

        fused = self.fusion(torch.cat((self.reduce(feat_half), sar_cues), dim=1))
        pattern_logits = self.pattern_head(fused)
        log_probs = self.marginalize(pattern_logits)
        return log_probs, pattern_logits
