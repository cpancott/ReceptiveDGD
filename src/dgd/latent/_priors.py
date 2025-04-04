import math
import torch


class gaussian:
    """
    This is a simple Gaussian prior used for initializing mixture model means

    Attributes
    ----------
    dim: int
        dimensionality of the space in which samples live
    mean: float
        value of the intended mean of the Normal distribution
    stddev: float
        value of the intended standard deviation

    Methods
    ----------
    sample(n)
        generates samples from the prior
    log_prob(z)
        returns log probability of a vector
    """

    def __init__(self, dim: int, mean: float, stddev: float):
        """Args:
        dim: dimensionality of the latent space
        mean: value for the mean of the prior
        stddev: value for the standard deviation of the prior
        """

        self.dim = dim
        self.mean = mean
        self.stddev = stddev
        self._distrib = torch.distributions.normal.Normal(mean, stddev)

    def sample(self, n):
        """sampling from torch Normal distribution"""
        return self._distrib.sample((n, self.dim))

    def log_prob(self, x):
        """compute log probability of the gaussian prior"""
        return self._distrib.log_prob(x)


class softball:
    """
    Approximate mollified uniform prior.
    It can be imagined as an m-dimensional ball.

    The logistic function creates a soft (differentiable) boundary.
    The prior takes a tensor with a batch of z
    vectors (last dim) and returns a tensor of prior log-probabilities.
    The sample function returns n samples from the prior (approximate
    samples uniform from the m-ball). NOTE: APPROXIMATE SAMPLING.

    Attributes
    ----------
    dim: int
        dimensionality of the space in which samples live
    radius: int
        radius of the m-ball
    sharpness: int
        sharpness of the differentiable boundary

    Methods
    ----------
    sample(n)
        generates samples from the prior with APPROXIMATE sampling
    log_prob(z)
        returns log probability of a vector
    """

    def __init__(self, dim: int, radius: int, sharpness=1):
        """Args:
        dim: dimensionality of the latent space
        radius: radius of the imagined m-ball
        sharpness: sharpness of the differentiable boundary
        """

        self.dim = dim
        self.radius = radius
        self.sharpness = sharpness
        self._norm = math.lgamma(1 + dim * 0.5) - dim * (
            math.log(radius) + 0.5 * math.log(math.pi)
        )

    def sample(self, n):
        """APPROXIMATE sampling of the softball prior"""
        # Return n random samples
        # Approximate: We sample uniformly from n-ball
        with torch.no_grad():
            # Gaussian sample
            sample = torch.randn((n, self.dim))
            # n random directions
            sample.div_(sample.norm(dim=-1, keepdim=True))
            # n random lengths
            local_len = self.radius * torch.pow(torch.rand((n, 1)), 1.0 / self.dim)
            sample.mul_(local_len.expand(-1, self.dim))
        return sample

    def log_prob(self, z):
        """compute log probability of the softball prior"""
        # Return log probabilities of elements of tensor (last dim assumed to be z vectors)
        return self._norm - torch.log(
            1 + torch.exp(self.sharpness * (z.norm(dim=-1) / self.radius - 1))
        )
