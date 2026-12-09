"""Owner of a loaded model instance; no device dependency at import time.

The model includes its structural modules and parameters; selected operator
bindings belong to ModelExecution. Structural model changes still require a
cold start; this is not a raw-tensor migration store.
"""


class ModelWeights:
    def __init__(self, create, load, path, synchronize):
        self.create, self.load, self.path = create, load, path
        self.synchronize = synchronize
        self.model = None

    def start(self):
        if self.model is not None:
            raise RuntimeError("model already loaded")
        self.model = self.create()
        self.load(self.model, self.path)

    def close(self):
        # Loading can enqueue device copies even if it subsequently fails.
        if self.model is not None:
            self.synchronize()
            self.model = None
