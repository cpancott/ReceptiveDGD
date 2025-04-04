import torch


def logNBdensity(k, m, r):
    """
    Negative Binomial NB(k;m,r), where m is the mean and k is "number of failures"
    r can be real number (and so can k)
    k, and m are tensors of same shape
    r is tensor of shape (1, n_genes)
    Returns the log NB in same shape as k
    """
    # remember that gamma(n+1)=n!
    eps = 1.0e-10  # this is under-/over-flow protection
    x = torch.lgamma(k + r)
    x -= torch.lgamma(r)
    x -= torch.lgamma(k + 1)
    x += k * torch.log(m * (r + m + eps) ** (-1) + eps)
    x += r * torch.log(r * (r + m + eps) ** (-1))
    return x
