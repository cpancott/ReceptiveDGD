import torch
import torch.nn as nn
import numpy as np

# from dgd.nn._outputmodule import *


class Decoder(nn.Module):
    """
    Class for the DGD decoder with output modules modelling data
    according to a modality-specific distribution.

    Attributes
    ----------
    main: torch.nn.modules.container.ModuleList
        the decoder portion shared between modalities (if multiple available)
        starts at representation and gives output to out_modules
    out_modules: torch.nn.modules.container.ModuleList
        modules taking into account a specific distribution for calculating loss
        can include more linear layers

    Methods
    ----------
    forward(z)
    loss(nn_output, target, scale=None, mod_id=None, feature_id=None, reduction='sum')
    log_prob(nn_output, target, scale=None, mod_id=None, feature_id=None, reduction='sum')
    """

    def __init__(self, fc: torch.nn.modules.container.ModuleList, output_modules: list):
        """Args:
        fc: ModuleList with the main neural network
        output_modules: list of output modules with one or more output modules
        """
        super(Decoder, self).__init__()

        self.main = fc
        self.out_modules = nn.ModuleList(output_modules)

        self.n_out_groups = len(output_modules)

    def forward(self, z):
        for i in range(len(self.main)):
            z = self.main[i](z)
        if self.n_out_groups == 1:
            out = self.out_modules[0](z)
        else:
            out = [outmod(z) for outmod in self.out_modules]
        return out

    def loss(
        self,
        nn_output,
        target,
        scale=None,
        mod_id=None,
        feature_id=None,
        reduction="sum",
    ):
        """return the negative log-probability"""
        log_prob = self.log_prob(
            nn_output, target, scale, mod_id, feature_id, reduction
        )
        if type(log_prob) is list:
            return [-elem for elem in log_prob]
        else:
            return -log_prob

    def log_prob(
        self,
        nn_output,
        target,
        scale=None,
        mod_id=None,
        feature_id=None,
        reduction="sum",
    ):
        """
        calculating the log probability

        This function is providied with different options of how the output should be provided.
        All log-probs can be summed into one value (reduction == 'sum'), summed per sample ('sample')
        or not reduced at all (thus giving a log-prob per feature per sample).

        There are additional options to compute only the loss of a specified output module
        or feature in a given module.
        """
        # here we make sure the inputs are in the correct type
        ## they can vary depending on the number of output modalities
        ### for multi-modal output: nn_output, target and scale can come as lists of tensors
        ### uni-modal output is used as simple tensors (for simplicity for the user),
        ### but has to be transformed here (for simplicity of code)
        if type(nn_output) is not list:
            nn_output = [nn_output]
            target = [target]
            scale = [scale]

        # conditional log_prob computation
        if reduction == "sum":
            log_prob = 0.0
            if mod_id is not None:
                if scale is None:
                    log_prob += (
                        self.out_modules[mod_id]
                        .log_prob(nn_output, target, feature_id=feature_id)
                        .sum()
                    )
                else:
                    log_prob += (
                        self.out_modules[mod_id]
                        .log_prob(nn_output, target, scale, feature_id=feature_id)
                        .sum()
                    )
            else:
                if scale is None:
                    for i in range(self.n_out_groups):
                        log_prob += (
                            self.out_modules[i].log_prob(nn_output[i], target[i]).sum()
                        )
                else:
                    for i in range(self.n_out_groups):
                        log_prob += (
                            self.out_modules[i]
                            .log_prob(nn_output[i], target[i], scale[i])
                            .sum()
                        )
        elif reduction == "sample":
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if mod_id is not None:
                log_prob = torch.zeros(nn_output.shape[:-1]).to(dev)
                if scale is None:
                    log_prob += (
                        self.out_modules[mod_id]
                        .log_prob(nn_output, target, feature_id=feature_id)
                        .sum(-1)
                    )
                else:
                    log_prob += (
                        self.out_modules[mod_id]
                        .log_prob(nn_output, target, scale, feature_id=feature_id)
                        .sum(-1)
                    )
            else:
                log_prob = torch.zeros(nn_output[0].shape[:-1]).to(dev)
                if scale is None:
                    for i in range(self.n_out_groups):
                        log_prob += (
                            self.out_modules[i]
                            .log_prob(nn_output[i], target[i])
                            .sum(-1)
                        )
                else:
                    for i in range(self.n_out_groups):
                        log_prob += (
                            self.out_modules[i]
                            .log_prob(nn_output[i], target[i], scale[i])
                            .sum(-1)
                        )
        else:
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if mod_id is not None:
                log_prob = torch.zeros(nn_output.shape).to(dev)
                if scale is None:
                    log_prob += self.out_modules[mod_id].log_prob(
                        nn_output, target, feature_id=feature_id
                    )
                else:
                    log_prob += self.out_modules[mod_id].log_prob(
                        nn_output, target, scale, feature_id=feature_id
                    )
            else:
                if self.n_out_groups == 1:
                    log_prob = torch.zeros(nn_output[0].shape).to(dev)
                    if scale is None:
                        log_prob += self.out_modules[0].log_prob(
                            nn_output[0], target[0]
                        )
                    else:
                        log_prob += self.out_modules[0].log_prob(
                            nn_output[0], target[0], scale[0]
                        )
                else:
                    log_prob = []
                    if scale is None:
                        for i in range(self.n_out_groups):
                            log_prob.append(torch.zeros(nn_output[0].shape).to(dev))
                            log_prob[-1] += self.out_modules[i].log_prob(
                                nn_output[i], target[i]
                            )
                    else:
                        for i in range(self.n_out_groups):
                            log_prob.append(torch.zeros(nn_output[0].shape).to(dev))
                            log_prob[-1] += self.out_modules[i].log_prob(
                                nn_output[i], target[i], scale[i]
                            )
        return log_prob
