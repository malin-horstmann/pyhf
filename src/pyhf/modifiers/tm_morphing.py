"""Custom pyhf modifier: template morphing (linear or bilinear Lagrange combination).

This modifier exactly replicates the "1D template morphing" approximation used
in calculate_limits.py (method #4).  It supports two modes, selected per sample
via the ``kind`` field in the modifier data:

linear   (background)
    delta = sum_k L_k(v) * T_k

    Templates: n arrays, one per node.
    T_k = bkg_hists[clf_k]  (background scored by basis classifier k)

bilinear (signal)
    delta = clip_renorm( sum_k L_k(v) * sum_i L_i(v) * T_{ik} )

    Templates: n*n arrays, ordered as templates[i*n + k] = T_{ik}.
    T_{ik} = basis_hists[clf_i][k]  (signal k scored by classifier i)

Spec format
-----------
Background sample:
{
    "name": "v",
    "type": "tm_morphing",
    "data": {
        "nodes":     [0.0, 5.0, 10.0],
        "kind":      "linear",
        "templates": [T_0, T_1, T_2]
    }
}

Signal sample:
{
    "name": "v",
    "type": "tm_morphing",
    "data": {
        "nodes":     [0.0, 5.0, 10.0],
        "kind":      "bilinear",
        "templates": [T_00, T_01, T_02, T_10, T_11, T_12, T_20, T_21, T_22]
    }
}

Both samples share the same "v" parameter.  A normfactor "mu" on the signal
sample gives:  E_signal = mu * bilinear_delta(v).
"""

import logging

import numpy as np
import pyhf
from pyhf import events, get_backend
from pyhf.parameters import ParamViewer

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _lagrange_weights(v, nodes):
    """Lagrange basis weights at scalar v for the given node list."""
    n       = len(nodes)
    weights = []
    for k in range(n):
        w = 1.0
        for j in range(n):
            if j != k:
                w *= (v - nodes[j]) / (nodes[k] - nodes[j])
        weights.append(w)
    return weights


def _clip_and_renorm(delta):
    """Clip negative bins to zero while preserving the pre-clip total yield."""
    expected = float(delta.sum())
    delta    = np.clip(delta, 0, None)
    if expected > 0 and delta.sum() > 0:
        delta *= expected / delta.sum()
    return delta


# ---------------------------------------------------------------------------
# Required parameter set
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

class tm_morphing_builder:
    """Collect per-sample template data during workspace assembly."""

    is_shared = True

    def __init__(self, config):
        self.builder_data     = {}
        self.config           = config
        self.required_parsets = {}
        self._mod_nodes       = {}

    # ------------------------------------------------------------------
    def collect(self, thismod, nom):
        if thismod:
            nodes     = [float(x) for x in thismod["data"]["nodes"]]
            kind      = thismod["data"]["kind"]
            templates = [[float(x) for x in t] for t in thismod["data"]["templates"]]
            mask      = [True]  * len(nom)
        else:
            nodes     = None
            kind      = None
            templates = None
            mask      = [False] * len(nom)
        return {"nodes": nodes, "kind": kind, "templates": templates, "mask": mask}

    # ------------------------------------------------------------------
    def append(self, key, channel, sample, thismod, defined_samp):
        n_bins = self.config.channel_nbins[channel]
        nom    = (
            [float(x) for x in defined_samp["data"]]
            if defined_samp
            else [0.0] * n_bins
        )

        self.builder_data.setdefault(key, {}).setdefault(sample, {}).setdefault(
            "data", {"nodes": None, "kind": None, "templates": None, "mask": []}
        )
        moddata = self.collect(thismod, nom)
        sdata   = self.builder_data[key][sample]["data"]

        if thismod:
            nodes = moddata["nodes"]
            if key not in self._mod_nodes:
                self._mod_nodes[key] = nodes
            if sdata["nodes"] is None:
                sdata["nodes"]     = nodes
                sdata["kind"]      = moddata["kind"]
                sdata["templates"] = moddata["templates"]
            else:
                # Multi-channel: extend each template
                for t_idx, t in enumerate(moddata["templates"]):
                    sdata["templates"][t_idx].extend(t)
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

                # Zero-template placeholder for samples without this modifier
                if sdata["nodes"] is None:
                    sdata["nodes"]     = nodes
                    sdata["kind"]      = "linear"
                    sdata["templates"] = [[0.0] * n_bins for _ in range(n_nodes)]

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

class tm_morphing_combined:
    name    = "tm_morphing"
    op_code = "addition"

    def __init__(self, modifiers, pdfconfig, builder_data, batch_size=None):
        if batch_size is not None:
            raise NotImplementedError("tm_morphing does not support batch mode")
        self.batch_size = None

        keys    = [f"{mtype}/{m}" for m, mtype in modifiers]
        lm_mods = [m for m, _ in modifiers]

        self.param_viewer = ParamViewer(
            (pdfconfig.npars,), pdfconfig.par_map, lm_mods
        )

        self._nodes         = []
        self._kinds         = []   # [n_mods][n_samples]
        self._templates_raw = []   # [n_mods][n_samples][n_templates] list-of-float-lists
        self._mask_raw      = []   # [n_mods][n_samples] list-of-bool-lists

        for m in keys:
            first_s = pdfconfig.samples[0]
            nodes   = builder_data[m][first_s]["data"]["nodes"]
            self._nodes.append(nodes)

            mod_tmpl, mod_mask, mod_kinds = [], [], []
            for s in pdfconfig.samples:
                s_data = builder_data[m][s]["data"]
                mod_tmpl.append(
                    [np.asarray(t).tolist() for t in s_data["templates"]]
                )
                mod_mask.append(np.asarray(s_data["mask"]).tolist())
                mod_kinds.append(s_data["kind"])

            self._templates_raw.append(mod_tmpl)
            self._mask_raw.append(mod_mask)
            self._kinds.append(mod_kinds)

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
        Returns tensor of shape (n_mods, n_global_samples, 1, n_global_bins).

        For each sample:
          kind="linear"   -> delta = sum_k L_k(v) * T_k
          kind="bilinear" -> delta = clip_renorm(sum_k sum_i L_k(v)*L_i(v)*T_{ik})
                             where templates[i*n_nodes + k] = T_{ik}
        """
        if not self.param_viewer.index_selection:
            return
        tensorlib, _ = get_backend()

        v_values  = self.param_viewer.get(pars)
        result_np = np.zeros(
            (self._n_mods, self._n_samples, 1, self._n_bins), dtype=float
        )

        for m_idx in range(self._n_mods):
            v_m     = float(v_values[m_idx])
            nodes   = self._nodes[m_idx]
            n       = len(nodes)
            lw      = _lagrange_weights(v_m, nodes)

            for s_idx in range(self._n_samples):
                kind      = self._kinds[m_idx][s_idx]
                templates = self._templates_raw[m_idx][s_idx]

                if kind == "linear":
                    # delta = sum_k L_k(v) * T_k
                    delta = sum(
                        lw[k] * np.asarray(templates[k])
                        for k in range(n)
                    )

                elif kind == "bilinear":
                    # delta = clip_renorm( sum_k L_k(v) * sum_i L_i(v) * T_{ik} )
                    # templates[i * n + k] = T_{ik}
                    delta = np.zeros(self._n_bins)
                    for k in range(n):
                        inner = sum(
                            lw[i] * np.asarray(templates[i * n + k])
                            for i in range(n)
                        )
                        delta += lw[k] * inner
                    delta = _clip_and_renorm(delta)

                else:
                    delta = np.zeros(self._n_bins)

                result_np[m_idx, s_idx, 0, :] = delta

        result = tensorlib.astensor(result_np)
        result = tensorlib.where(self.lm_mask, result, self.lm_default)
        return result
