"""Custom pyhf modifier: Lagrange polynomial morphing.

The modifier computes an additive delta:

    delta(v) = sum_k L_k(v) * T_k

where L_k(v) is the k-th Lagrange polynomial evaluated at the free parameter v,
and T_k is the k-th basis template.

Spec format
-----------
{
    "name": "v",
    "type": "lagrange_morphing",
    "data": {
        "nodes":     [0.0, 5.0, 10.0],
        "templates": [
            [t0_bin0, t0_bin1, ...],
            [t1_bin0, t1_bin1, ...],
            [t2_bin0, t2_bin1, ...]
        ]
    }
}

Typical signal sample structure
--------------------------------
{
    "name":  "signal",
    "data":  [0.0, 0.0, ...],          # zeros — morphing provides the full shape
    "modifiers": [
        {"name": "v",  "type": "lagrange_morphing", "data": {...}},
        {"name": "mu", "type": "normfactor",         "data": null}
    ]
}

Expected signal = mu * sum_k L_k(v) * T_k
"""

import logging

import numpy as np
import pyhf
from pyhf import get_backend, events
from pyhf.parameters import ParamViewer

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _lagrange_weights(v, nodes):
    """Compute Lagrange basis weights at scalar v for the given node list."""
    n = len(nodes)
    weights = []
    for k in range(n):
        w = 1.0
        for j in range(n):
            if j != k:
                w *= (v - nodes[j]) / (nodes[k] - nodes[j])
        weights.append(w)
    return weights


# ---------------------------------------------------------------------------
# Required parameter set (called by pyhf during model building)
# ---------------------------------------------------------------------------

def required_parset(sample_data, modifier_data):
    nodes = modifier_data["nodes"]
    return {
        "paramset_type": "unconstrained",
        "n_parameters":  1,
        "is_scalar":     True,
        "inits":         (float(nodes[0]),),
        "bounds":        ((float(nodes[0]) - 1.0, float(nodes[-1]) + 1.0),),
        "fixed":         False,
    }


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------

class lagrange_morphing_builder:
    """Collect per-sample basis templates during workspace assembly."""

    is_shared = True

    def __init__(self, config):
        self.builder_data   = {}
        self.config         = config
        self.required_parsets = {}
        self._mod_nodes     = {}   # modifier key -> list of node floats

    # ------------------------------------------------------------------
    def collect(self, thismod, nom):
        if thismod:
            nodes     = [float(x) for x in thismod["data"]["nodes"]]
            templates = [[float(x) for x in t] for t in thismod["data"]["templates"]]
            mask      = [True]  * len(nom)
        else:
            nodes     = None
            templates = None
            mask      = [False] * len(nom)
        return {"nodes": nodes, "templates": templates, "mask": mask}

    # ------------------------------------------------------------------
    def append(self, key, channel, sample, thismod, defined_samp):
        n_bins = self.config.channel_nbins[channel]
        nom    = (
            [float(x) for x in defined_samp["data"]]
            if defined_samp
            else [0.0] * n_bins
        )

        self.builder_data.setdefault(key, {}).setdefault(sample, {}).setdefault(
            "data", {"nodes": None, "templates": None, "mask": []}
        )
        moddata = self.collect(thismod, nom)
        sdata   = self.builder_data[key][sample]["data"]

        if thismod:
            nodes = moddata["nodes"]
            if key not in self._mod_nodes:
                self._mod_nodes[key] = nodes
            if sdata["nodes"] is None:
                # first channel for this (modifier, sample) pair
                sdata["nodes"]     = nodes
                sdata["templates"] = moddata["templates"]
            else:
                # multi-channel: extend each basis template
                for k, t in enumerate(moddata["templates"]):
                    sdata["templates"][k].extend(t)
            self.required_parsets.setdefault(
                thismod["name"],
                [required_parset(
                    defined_samp["data"] if defined_samp else nom,
                    thismod["data"],
                )],
            )

        sdata["mask"].extend(moddata["mask"])

    # ------------------------------------------------------------------
    def finalize(self):
        default_backend = pyhf.default_backend

        for key, modifier in self.builder_data.items():
            nodes   = self._mod_nodes.get(key, [])
            n_nodes = len(nodes)

            for sample_name, sample in modifier.items():
                sdata  = sample["data"]
                n_bins = len(sdata["mask"])

                # Fill zero placeholder for samples without this modifier
                if sdata["nodes"] is None:
                    sdata["nodes"]     = nodes
                    sdata["templates"] = [[0.0] * n_bins for _ in range(n_nodes)]

                # Convert to default-backend tensors
                sdata["mask"]      = default_backend.astensor(
                    sdata["mask"], dtype="bool"
                )
                sdata["templates"] = [
                    default_backend.astensor(t) for t in sdata["templates"]
                ]

        return self.builder_data


# ---------------------------------------------------------------------------
# Combined (called during PDF evaluation)
# ---------------------------------------------------------------------------

class lagrange_morphing_combined:
    name    = "lagrange_morphing"
    op_code = "addition"

    def __init__(self, modifiers, pdfconfig, builder_data, batch_size=None):
        if batch_size is not None:
            raise NotImplementedError(
                "lagrange_morphing does not support batch mode"
            )
        self.batch_size = None

        keys    = [f"{mtype}/{m}" for m, mtype in modifiers]
        lm_mods = [m for m, _ in modifiers]

        self.param_viewer = ParamViewer(
            (pdfconfig.npars,), pdfconfig.par_map, lm_mods
        )

        # Store raw Python lists so _precompute can re-tensorize on backend change
        self._nodes          = []   # [n_mods] list-of-lists
        self._templates_raw  = []   # [n_mods][n_samples][n_nodes] list-of-float-lists
        self._mask_raw       = []   # [n_mods][n_samples] list-of-bool-lists

        for m in keys:
            # nodes (finalize has filled them for every sample; use first sample)
            first_s = pdfconfig.samples[0]
            nodes   = builder_data[m][first_s]["data"]["nodes"]
            self._nodes.append(nodes)

            mod_tmpl, mod_mask = [], []
            for s in pdfconfig.samples:
                s_data = builder_data[m][s]["data"]
                mod_tmpl.append(
                    [np.asarray(t).tolist() for t in s_data["templates"]]
                )
                mod_mask.append(np.asarray(s_data["mask"]).tolist())

            self._templates_raw.append(mod_tmpl)
            self._mask_raw.append(mod_mask)

        self._n_mods    = len(keys)
        self._n_samples = len(pdfconfig.samples)
        self._n_nodes   = len(self._nodes[0]) if self._nodes else 0
        self._n_bins    = (
            len(self._templates_raw[0][0][0]) if self._templates_raw else 0
        )

        self._precompute()
        events.subscribe("tensorlib_changed")(self._precompute)

    # ------------------------------------------------------------------
    def _precompute(self):
        if not self.param_viewer.index_selection:
            return
        tensorlib, _ = get_backend()

        mask_np = np.zeros(
            (self._n_mods, self._n_samples, 1, self._n_bins), dtype=bool
        )
        for m in range(self._n_mods):
            for s in range(self._n_samples):
                mask_np[m, s, 0, :] = self._mask_raw[m][s]

        self.lm_mask    = tensorlib.astensor(mask_np, dtype="bool")
        self.lm_default = tensorlib.zeros(mask_np.shape)

    # ------------------------------------------------------------------
    def apply(self, pars):
        """
        Returns
        -------
        tensor of shape (n_mods, n_global_samples, n_alphas=1, n_global_bins)
        """
        if not self.param_viewer.index_selection:
            return
        tensorlib, _ = get_backend()

        # v values: shape (n_mods,)
        v_values  = self.param_viewer.get(pars)
        result_np = np.zeros(
            (self._n_mods, self._n_samples, 1, self._n_bins), dtype=float
        )

        for m_idx in range(self._n_mods):
            v_m     = float(v_values[m_idx])
            nodes   = self._nodes[m_idx]
            weights = _lagrange_weights(v_m, nodes)

            for s_idx in range(self._n_samples):
                delta = sum(
                    weights[k] * np.asarray(self._templates_raw[m_idx][s_idx][k])
                    for k in range(self._n_nodes)
                )
                # clip_and_renorm: Lagrange weights can be negative between nodes,
                # producing negative bins.  Clip to zero while rescaling to
                # preserve the total expected yield.
                expected = float(delta.sum())
                delta    = np.clip(delta, 0, None)
                if expected > 0 and delta.sum() > 0:
                    delta *= expected / delta.sum()
                result_np[m_idx, s_idx, 0, :] = delta

        result = tensorlib.astensor(result_np)
        result = tensorlib.where(self.lm_mask, result, self.lm_default)
        return result
