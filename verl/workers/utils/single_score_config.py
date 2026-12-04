"""Side-effect-free selection of the full-coordinate joint-probe implementation."""


def use_single_score_backward(probe_cfg, c1_cfg, ghost_cfg, *, backward_mode):
    """Select the joint backward path for matching full-coordinate subspaces.

    False selects separate score and gradient backward passes. None selects
    automatically from the parameter geometry and backward mode; True requires
    matching full-coordinate subspaces and separate mode.
    """
    requested = probe_cfg.get("probe_single_score_backward", None)
    if requested is not None and not isinstance(requested, bool):
        raise TypeError("probe_single_score_backward must be boolean or null (auto)")
    eligible = (
        backward_mode == "separate"
        and bool(c1_cfg.get("full_coordinates", False))
        and not bool(probe_cfg.get("probe_align_ghost_to_c1_sketch", False))
        and all(c1_cfg.get(k) == ghost_cfg.get(k) for k in
                ("module_mode", "module_filter", "last_n_layers", "include_lm_head"))
    )
    if requested is True and not eligible:
        raise ValueError("single-score joint requires matching full-coordinate subspaces and separate mode")
    return eligible if requested is None else requested
