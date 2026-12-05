"""CNN-LSTM (BLUEPRINT §8.3): shared per-step CNN encoder -> per-location LSTM over time on the
downsampled map -> decoder with skips from the last step. TODO(M4): implement; keep the
interface (B, T, C, H, W) -> (B, n_horizons, H, W) identical to ConvLSTMNet."""
