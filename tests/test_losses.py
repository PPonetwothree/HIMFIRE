import numpy as np
import pytest

torch = pytest.importorskip("torch")

from himfire.models.dl.losses import focal_loss


def test_focal_loss_ignores_nan_targets():
    logits = torch.zeros(1, 1, 2, 2, requires_grad=True)
    targets = torch.tensor([[[[1.0, float("nan")], [0.0, 1.0]]]])
    mask = torch.ones_like(targets, dtype=torch.bool)
    loss = focal_loss(logits, targets, mask)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()
    assert logits.grad[0, 0, 0, 1] == 0
    assert np.isfinite(loss.item())


def test_convlstm_output_shape():
    from himfire.models.dl.convlstm import ConvLSTMNet

    net = ConvLSTMNet(in_ch=5, enc_ch=16, hidden=(16, 16), n_horizons=3)
    out = net(torch.zeros(2, 4, 5, 32, 32))
    assert out.shape == (2, 3, 32, 32)
