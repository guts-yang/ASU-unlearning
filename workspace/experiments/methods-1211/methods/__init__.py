"""Method registry. Import order is the ranking order used in the idea report."""
from __future__ import annotations

REGISTRY = {
    "K01": ("methods.k01_second_order", "SecondOrderBinding"),
    "K02": ("methods.k02_donor_gate", "DonorConsistencyGate"),
    "K03": ("methods.k03_mixed_effects", "MixedEffectsIdentity"),
    "K04": ("methods.k04_group_fixed", "GroupFixedSubstitution"),
    "K05": ("methods.k05_retain_nullspace", "RetainNullspaceGate"),
    "K06": ("methods.k06_feasible_set", "OneSidedFeasibleSet"),
    "K07": ("methods.k07_dict_atom", "DictionaryAtomSuppression"),
    "K08": ("methods.k08_bilevel", "BilevelAntiRecovery"),
    "K09": ("methods.k09_cross_layer_cone", "CrossLayerCone"),
    "K10": ("methods.k10_equivariance", "EquivarianceConsistency"),
    "K11": ("methods.k11_rmt_spectral", "RMTSpectralGate"),
    "K12": ("methods.k12_identity_anchor", "IdentityAnchor"),
}

ORDER = ["K01", "K02", "K03", "K04", "K05", "K06", "K07", "K08", "K09", "K10", "K11", "K12"]


def load_method(method_id: str):
    if method_id not in REGISTRY:
        raise KeyError(f"unknown method {method_id}; expected one of {ORDER}")
    module_name, class_name = REGISTRY[method_id]
    module = __import__(module_name, fromlist=[class_name])
    return getattr(module, class_name)()


def self_test_all():
    """Import and self-test every method; never touches a real model."""
    import json

    report = {}
    for method_id in ORDER:
        try:
            method = load_method(method_id)
            result = method.self_test()
            report[method_id] = {"title": method.TITLE, "ok": bool(result.get("ok", True)),
                                 "detail": result}
        except Exception as exc:  # surface the failure instead of hiding it
            report[method_id] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    report["ALL_OK"] = all(entry.get("ok", False) for key, entry in report.items() if key != "ALL_OK")
    return json.loads(json.dumps(report, default=str))
