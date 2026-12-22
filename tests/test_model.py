"""Checks for lunar.model and lunar.training.

Run with:  python tests/test_model.py   (or pytest, if installed)
"""

import numpy as np
import torch

from lunar.model import AttentionBlock, UNet
from lunar.training import DIHEDRAL, augment, masked_loss, score_band_weights, unaugment

G = 64          # small grid so the tests run fast; a depth-5 U-Net bottoms out at 2x2


def test_untrained_model_outputs_zero():
    """Zero-initialized last layer: an untrained model's prediction is exactly the base map."""
    for attention in ((), (4, 2)):
        m = UNet(9, width=8, grid=G, attention=attention)
        assert torch.equal(m(torch.randn(2, 9, G, G)), torch.zeros(2, 2, G, G))


def test_custom_widths():
    """widths sets each level's channels; the output shape and the zero start are unchanged."""
    m = UNet(23, widths=(24, 32, 48), grid=G)
    assert m.down[0][0].out_channels == 24 and m.down[2][0].out_channels == 48 and len(m.up) == 2
    assert torch.equal(m(torch.randn(2, 23, G, G)), torch.zeros(2, 2, G, G))


def test_attention_block_starts_as_pass_through():
    blk = AttentionBlock(32, 4)
    x = torch.randn(3, 32, 4, 4)
    assert torch.equal(blk(x), x)


def test_hybrid_starts_identical_to_plain_unet():
    """With the same conv weights, plain and hybrid U-Nets give the same features at the start."""
    torch.manual_seed(0)
    plain = UNet(9, width=8, grid=G)
    hybrid = UNet(9, width=8, grid=G, attention=(4, 2))
    torch.nn.init.normal_(plain.out.weight)                       # so the outputs are not just zero
    missing, unexpected = hybrid.load_state_dict(plain.state_dict(), strict=False)  # copy every conv weight
    assert not unexpected and all(k.startswith("attn.") for k in missing)
    x = torch.randn(2, 9, G, G)
    plain.eval(); hybrid.eval()
    assert torch.allclose(plain(x), hybrid(x), atol=1e-5)


def test_zero_start_still_learns():
    """Unlike a final ReLU, the zero start is not a dead end: one step moves the output both ways."""
    torch.manual_seed(0)
    m = UNet(9, width=8, grid=G, attention=(4,))
    opt = torch.optim.Adam(m.parameters(), 1e-2)
    x = torch.randn(2, 9, G, G)
    target = torch.randn(2, 2, G, G)                               # needs negative and positive corrections
    for _ in range(5):
        loss = ((m(x) - target) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    out = m(x)
    assert (out < 0).any() and (out > 0).any()
    assert ((out - target) ** 2).mean() < (target ** 2).mean()


def test_attention_sizes_must_exist():
    try:
        UNet(9, grid=G, attention=(5,))
    except ValueError:
        return
    raise AssertionError("a 5x5 attention level should be rejected")


def test_masked_loss_ignores_unscored_pixels():
    torch.manual_seed(0)
    truth = torch.randn(2, 2, 8, 8) * 10
    mask = torch.rand(2, 2, 8, 8) > 0.3
    pred = truth + torch.randn(2, 2, 8, 8)
    loss, per_band = masked_loss(pred, truth, mask)
    pred2 = torch.where(mask, pred, pred + 1000.0)                   # wreck only the unscored pixels
    loss2, _ = masked_loss(pred2, truth, mask)
    assert torch.allclose(loss, loss2)
    for k in range(2):                                              # matches a direct per-band computation
        e = ((pred - truth)[:, k][mask[:, k]] / 10) ** 2
        assert torch.allclose(per_band[k], e.mean())


def test_augment_keeps_everything_aligned():
    """Inputs, targets, and masks must get the same rotation and flip."""
    img = torch.arange(G * G, dtype=torch.float32).reshape(G, G)
    x = torch.stack([img, img * 2])
    pl = torch.stack([img + 1, img - 1])
    mask = (img % 3 == 0).expand(2, G, G)
    for k in range(4):
        for flip in (False, True):
            xa, pla, ma = augment([x, pl, mask], k, flip)
            assert torch.equal(xa[1], xa[0] * 2)
            assert torch.equal(pla[0], xa[0] + 1) and torch.equal(pla[1], xa[0] - 1)
            assert torch.equal(ma[0], xa[0] % 3 == 0)
    # and the 8 transforms are all different (a real augmentation, not a no-op)
    seen = {tuple(augment([img], k, f)[0].flatten()[:4].tolist()) for k in range(4) for f in (False, True)}
    assert len(seen) == 8


def test_unaugment_inverts_every_view():
    x = torch.randn(2, 3, 8, 8)
    for k, flip in DIHEDRAL:
        assert torch.equal(unaugment(augment([x], k, flip)[0], k, flip), x)
    assert len({tuple(augment([x], k, f)[0].flatten()[:20].tolist()) for k, f in DIHEDRAL}) == 8


def test_band_weights():
    """Equal weights give the old 50/50 mean; score weights favor the band with the smaller error."""
    pred, truth = torch.zeros(1, 2, 4, 4), torch.ones(1, 2, 4, 4)
    truth[:, 1] *= 2
    mask = torch.ones(1, 2, 4, 4, dtype=torch.bool)
    plain, per_band = masked_loss(pred, truth, mask)
    same, _ = masked_loss(pred, truth, mask, [1.0, 1.0])
    assert torch.allclose(plain, same) and torch.allclose(plain, per_band.mean())
    w = score_band_weights([3.0, 3.3])
    assert abs(sum(w) / 2 - 1) < 1e-9 and abs(w[0] / w[1] - (3.3 / 3.0) ** 2) < 1e-9


def test_quarter_pixel_channels_follow_the_rotation():
    """Augmenting 2x2 quarter-pixel channels must equal augmenting the half-pixel image they come from."""
    from lunar.training import quad_range
    fine = torch.randn(1, 16, 16)                                  # a half-pixel image
    q = torch.nn.functional.pixel_unshuffle(fine, 2)               # its 4 quarter maps, row-major
    x = torch.cat([torch.randn(2, 8, 8), q, torch.randn(1, 8, 8)])  # other channels around them
    assert quad_range(["a", "b", "lit_q0", "lit_q1", "lit_q2", "lit_q3", "c"]) == (2, 6)
    for k, flip in DIHEDRAL:
        got = augment([x], k, flip, (2, 6))[0]
        want = torch.rot90(fine, k, dims=(-2, -1))
        want = torch.flip(want, dims=(-1,)) if flip else want
        assert torch.equal(got[2:6], torch.nn.functional.pixel_unshuffle(want, 2))
        assert torch.equal(got[:2], augment([x[:2]], k, flip)[0]) and torch.equal(got[6:], augment([x[6:]], k, flip)[0])


def test_noise_weights_and_smooth_model():
    from lunar.training import noise_weights
    lit = torch.tensor([[[1.0, 1.0, 0.0]]]); cos = torch.tensor([[[0.1, -0.1, 0.1]]])
    w = noise_weights(lit, cos, 1.0)
    assert w.shape == (1, 2, 1, 3) and w[0, 0, 0, 0] > w[0, 0, 0, 1] > 0
    m = UNet(5, out_channels=4, width=4, depth=3, grid=32, smooth=True)
    assert torch.equal(m(torch.randn(2, 5, 32, 32)), torch.zeros(2, 4, 32, 32))


def test_grad_loss():
    from lunar.training import grad_loss
    truth = torch.randn(2, 2, 16, 16) * 5
    mask = torch.ones(2, 2, 16, 16, dtype=torch.bool)
    assert float(grad_loss(truth + 3.0, truth, mask)) < 1e-12          # a constant offset has no gradient error
    assert float(grad_loss(truth + torch.randn_like(truth), truth, mask)) > 0
    pred = truth.clone()
    pred[:, :, 5, 5] += 10.0                                            # one wrong pixel ...
    mask[:, :, 5, 5] = False                                            # ... that is not scored
    assert float(grad_loss(pred, truth, mask)) < 1e-12


def test_optional_blocks_keep_the_plain_init():
    """With the same seed, adding ASPP or attention leaves every shared weight, and the output, unchanged."""
    torch.manual_seed(0); plain = UNet(5, width=4)
    after_plain = torch.rand(1)
    for kw in ({"aspp": True}, {"attention": (16,)}):
        torch.manual_seed(0); other = UNet(5, width=4, **kw)
        assert torch.equal(torch.rand(1), after_plain)                  # same RNG state afterwards: same data order
        po, oo = plain.state_dict(), other.state_dict()
        assert all(torch.equal(po[k], oo[k]) for k in po)
        x = torch.randn(1, 5, 256, 256)
        plain.eval(); other.eval()
        with torch.no_grad():
            plain.out.weight.normal_(); other.out.weight.copy_(plain.out.weight)
            assert torch.allclose(plain(x), other(x), atol=1e-5)
            torch.nn.init.zeros_(plain.out.weight)


def test_fast_eval_matches_official():
    """The training-time RMSE (official=False) equals the organizers' metric on the same predictions."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from train import evaluate
    from lunar.data import load_metadata
    try:
        meta = load_metadata()
    except FileNotFoundError:
        print("SKIP  metadata.json not available")
        return
    g = torch.Generator().manual_seed(0)
    data = [{"x": torch.randn(3, 4, 32, 32, generator=g), "formula": 100 + 20 * torch.rand(3, 2, 32, 32, generator=g),
             "pl": 100 + 20 * torch.rand(3, 2, 32, 32, generator=g),
             "mask": torch.rand(3, 2, 32, 32, generator=g) > 0.3} for _ in range(3)]
    torch.manual_seed(0); m = UNet(4, width=4, depth=2, grid=32)
    torch.nn.init.normal_(m.out.weight, std=0.1)       # a nonzero correction, so the network matters
    base = torch.zeros(1, 2, 1, 1)
    fast = evaluate(m, data, meta, base, True, "cpu", official=False)
    full = evaluate(m, data, meta, base, True, "cpu")
    for b in ("415", "58"):
        assert abs(fast["per_band"][b]["rmse_db_masked"] - full["per_band"][b]["rmse_db_masked"]) < 1e-4
    assert abs(fast["combined_rmse_db_masked"] - full["combined_rmse_db_masked"]) < 1e-4


if __name__ == "__main__":
    tests = [(k, v) for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print(f"PASS  {name}")
    print(f"\n{len(tests)} passed")
