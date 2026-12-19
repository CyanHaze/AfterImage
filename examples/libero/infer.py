"""Send one synthetic LIBERO observation to a running AfterImage policy."""

from openpi_client.websocket_client_policy import WebsocketClientPolicy

from openpi.policies.libero_policy import make_libero_example


def main():
    policy = WebsocketClientPolicy(host="127.0.0.1", port=8000)
    observation = make_libero_example()
    observation["prompt"] = "pick up the black bowl"
    actions = policy.infer(observation)["actions"]
    print(f"Predicted action chunk shape: {actions.shape}")


if __name__ == "__main__":
    main()
