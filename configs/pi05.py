"""π₀.₅ uses the stored actions and starts its suffix with an action token."""

from ._libero import matched_pair


def get_configs():
    """Return the pi05_stock and pi05_cora training recipes."""
    return matched_pair(
        backbone="pi05",
        init="pi05_libero",
        asset_id="guidedvla_libero_477f79595e4b",
        action_query_offset=0,
        extra_delta_transform=False,
    )
