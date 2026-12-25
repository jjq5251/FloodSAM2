import torch
from torch import nn
from torch.nn import functional as F


def build_pattern_targets(labels: torch.Tensor) -> torch.Tensor:
    """Convert binary masks (B, H, W) into 16-class 2x2 joint pattern targets (B, H/2, W/2)."""
    bits = F.pixel_unshuffle(labels.unsqueeze(1).to(torch.long), 2)
    return bits[:, 0] + 2 * bits[:, 1] + 4 * bits[:, 2] + 8 * bits[:, 3]


class FloodSAM2Loss(nn.Module):
    """Joint training objective for FloodSAM2.

    Combines pixelwise cross-entropy, Soft Dice loss, coarse occupancy BCE loss,
    all-block 16-class pattern loss, and boundary-focused mixed-pattern loss.
    """

    def __init__(
        self,
        lambda_dice: float = 0.3,
        lambda_occ: float = 0.1,
        lambda_pat: float = 0.1,
        lambda_mix: float = 0.015,
        smooth: float = 1.0,
    ) -> None:
        super().__init__()
        self.lambda_dice = float(lambda_dice)
        self.lambda_occ = float(lambda_occ)
        self.lambda_pat = float(lambda_pat)
        self.lambda_mix = float(lambda_mix)
        self.smooth = float(smooth)

    def _soft_dice_loss(self, log_probs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        fg_prob = log_probs[:, 1].exp()
        tgt = targets.float()
        inter = (fg_prob * tgt).sum(dim=(1, 2))
        denom = fg_prob.sum(dim=(1, 2)) + tgt.sum(dim=(1, 2))
        return 1.0 - ((2.0 * inter + self.smooth) / (denom + self.smooth)).mean()

    def forward(
        self,
        log_probs: torch.Tensor,
        occ_logits: torch.Tensor,
        pattern_logits: torch.Tensor,
        targets: torch.Tensor,
    ):
        targets_long = targets.long()
        l_ce = F.nll_loss(log_probs, targets_long)
        l_dice = self._soft_dice_loss(log_probs, targets_long)

        occ_target = F.adaptive_avg_pool2d(targets.float().unsqueeze(1), occ_logits.shape[-2:])
        l_occ = F.binary_cross_entropy_with_logits(occ_logits, occ_target)

        pat_targets = build_pattern_targets(targets_long)
        l_pat = F.cross_entropy(pattern_logits, pat_targets)

        mixed_mask = (pat_targets > 0) & (pat_targets < 15)
        if mixed_mask.any():
            l_mix = F.cross_entropy(
                pattern_logits.permute(0, 2, 3, 1)[mixed_mask],
                pat_targets[mixed_mask],
            )
        else:
            l_mix = pattern_logits.new_zeros(())

        total = (
            l_ce
            + self.lambda_dice * l_dice
            + self.lambda_occ * l_occ
            + self.lambda_pat * l_pat
            + self.lambda_mix * l_mix
        )
        stats = {
            "loss": float(total.detach()),
            "ce": float(l_ce.detach()),
            "dice": float(l_dice.detach()),
            "occ": float(l_occ.detach()),
            "pat": float(l_pat.detach()),
            "mix": float(l_mix.detach()),
        }
        return total, stats
