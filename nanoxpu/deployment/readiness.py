"""HTTP readiness transport with explicit client ownership."""
import httpx


class ReadinessClient:
    def __init__(self, client=None):
        self.client = httpx.Client(timeout=3, trust_env=False) if client is None else client
        self.owned = client is None

    def get(self, spec, path, token=None):
        headers = {"Authorization": "Bearer " + token} if token else {}
        return self.client.get(spec.url + path, headers=headers)

    def close(self):
        if self.owned:
            self.client.close()
