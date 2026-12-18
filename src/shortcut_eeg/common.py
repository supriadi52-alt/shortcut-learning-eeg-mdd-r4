"""Helpers shared by the training workers: band occlusion and batched prediction."""
import numpy as np
import torch

BANDS = {'none': None, 'delta': (0.5, 4), 'theta': (4, 8), 'alpha': (8, 13), 'beta': (13, 30), 'gamma': (30, 45)}
def occlude(x, band):   # zero the FFT bins of one band (test-time occlusion, no retraining)
    if band is None: return x
    f = np.fft.rfftfreq(x.shape[-1], 1 / 250.); Xf = np.fft.rfft(x, axis=-1); Xf[..., (f >= band[0]) & (f < band[1])] = 0
    return np.fft.irfft(Xf, n=x.shape[-1], axis=-1).astype(np.float32)


def predict(model, X, dev, bs=256, fp32_fallback=True):
    """Probability of class 1 for every row of X.

    With fp32_fallback, a batch whose mixed-precision output is not finite is predicted again in float32
    (benchmark runs); without it, the plain mixed-precision path is used (cross-dataset runs).
    """
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = torch.from_numpy(X[i:i + bs]).to(dev)
            with torch.autocast(dev.type, enabled=dev.type == 'cuda'):
                o = model(xb)
            o = (o[0] if isinstance(o, tuple) else o).float()
            if fp32_fallback and not torch.isfinite(o).all():   # fp16 overflow on extreme segments -> this batch again in float32
                with torch.autocast(dev.type, enabled=False): o = model(xb); o = (o[0] if isinstance(o, tuple) else o).float()
            out.append(torch.softmax(o, 1)[:, 1].cpu().numpy())
    return np.concatenate(out)
