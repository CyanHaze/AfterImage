"""π₀ predicts action deltas after a continuous state token."""

from ._libero import matched_pair


def get_configs():
    """Return the pi0_stock and pi0_cora training recipes."""
    return matched_pair(
        backbone="pi0",
        init="pi0_base",
        asset_id="guidedvla_libero_pi0_legacy_delta_477f79595e4b",
        action_query_offset=1,
        extra_delta_transform=True,
    )
