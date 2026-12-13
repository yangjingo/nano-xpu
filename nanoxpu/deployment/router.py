"""Pinned external router adapter; the router process remains externally owned."""


class RouterAdapter:
    def __init__(self, topology):
        self.topology = topology

    def argv(self, profile, workers):
        host = "127.0.0.1" if profile.ssh == "local" else "0.0.0.0"
        return [profile.router.executable, "--host", host, "--port", str(profile.router.port),
                "--policy", profile.router.policy, "--health-check-endpoint", "/ready", "--disable-retries",
                "--request-timeout-secs", str(profile.timeouts.request_seconds),
                "--worker-startup-timeout-secs", str(profile.timeouts.startup_seconds),
                *self.topology.router_args(workers)]

    def pool_ready(self, workers, observed):
        expected = self.topology.expected_workers(workers)
        healthy = {(worker.get("url"), worker.get("worker_type"))
                   for worker in observed if worker.get("is_healthy") is True}
        return healthy == expected and len(observed) == len(expected)
