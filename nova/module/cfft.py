import torch


def fft_lowpass(x, k):

    _, Q, C = x.shape
    if Q==0: return x
    
    dtype = x.dtype
    x = x.float()
    Xf = torch.fft.fft(x, dim=-1)
    Xf = torch.fft.fftshift(Xf, dim=-1)

    mask = torch.zeros(C, device=x.device, dtype=torch.bool)

    center = C // 2 if k == 1 else (C - 1) // 2

    if isinstance(k, int):
        start = max(center - (k // 2), 0)
        end = min(center + (k // 2) + (k % 2), C)
        mask[start:end] = True
    else:
        m1, m2 = k
        k1, k2 = int(m1*C), int(m2*C)
        assert 0 <= k1 < k2 <= C
        start2 = max(center - (k2 // 2), 0)
        end2 = min(center + (k2 // 2) + (k2 % 2), C)
        start1 = max(center - (k1 // 2), 0)
        end1 = min(center + (k1 // 2) + (k1 % 2), C)
        mask[start2:end2] = True
        mask[start1:end1] = False  

    Xf_filtered = Xf * mask

    Xf_filtered = torch.fft.ifftshift(Xf_filtered, dim=-1)
    x_recon = torch.fft.ifft(Xf_filtered, dim=-1).real

    orig_norm = torch.linalg.norm(x, dim=-1, ord=2)
    new_norm = torch.linalg.norm(x_recon, dim=-1, ord=2)
    scale = (orig_norm / (new_norm + 1e-8)).unsqueeze(-1)
    x_recon = x_recon * scale

    return x_recon.to(dtype)





def filter_qkv(q, k, v, mode, n_pre=1024):
    target, domain, band = mode.split("__")

    if "-" in band:
        low, high = map(float, band.split("-"))
        assert 0 <= low < high <= 1
        width = (low, high)
    else:
        width = int(band)

    def apply_filter(x):
        if domain == "all":
            return fft_lowpass(x, width)

        pre = x[:, :n_pre, :]
        post = x[:, n_pre:, :]

        if domain == "pre":
            pre = fft_lowpass(pre, width)
        elif domain == "post":
            post = fft_lowpass(post, width)
        else:
            raise ValueError(f"Invalid domain: {domain}")

        return torch.cat([pre, post], dim=1)

    if not target or set(target) - set("qkv"):
        raise ValueError(f"Invalid target: {target}")

    if "q" in target:
        q = apply_filter(q)
    if "k" in target:
        k = apply_filter(k)
    if "v" in target:
        v = apply_filter(v)

    return q, k, v

