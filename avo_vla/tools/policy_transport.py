# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Bounded websocket transport with acknowledged per-episode RNG reset."""
from avo_vla.harness.contracts import InfrastructureError

class PolicyTransport:
    def __init__(self, host, port, timeout=120):
        import websockets.sync.client
        from openpi_client import msgpack_numpy
        self.codec = msgpack_numpy
        self.packer = msgpack_numpy.Packer()
        self.timeout = timeout
        try:
            self.ws = websockets.sync.client.connect(
                f"ws://{host}:{port}", compression=None, max_size=None,
                open_timeout=timeout, close_timeout=5, ping_interval=None,
            )
            self.metadata = self._receive()
        except Exception as exc:
            if hasattr(self, "ws"):
                self.ws.close()
            raise InfrastructureError(f"Policy connection failed: {exc}") from exc

    def _receive(self):
        response = self.ws.recv(timeout=self.timeout)
        if isinstance(response, str):
            raise InfrastructureError(f"Policy server error: {response}")
        result = self.codec.unpackb(response)
        if not isinstance(result, dict):
            raise InfrastructureError("Policy response must be a mapping")
        return result

    def _request(self, data):
        try:
            self.ws.send(self.packer.pack(data))
            return self._receive()
        except Exception as exc:
            raise InfrastructureError(f"Policy request failed: {exc}") from exc

    def reset(self, seed):
        result = self._request({"reset": True, "seed": seed})
        if result.get("reset_finished") is not True or result.get("seed") != seed:
            raise InfrastructureError("Server did not acknowledge requested seed; use scripts/serve_harness_policy.py")
        return result

    def infer(self, observation):
        return self._request(observation)

    def add_buffer(self, buffer):
        result = self._request(buffer)
        if result.get("add_buffer_finished") is not True:
            raise InfrastructureError("History update was not acknowledged")
        return result

    def close(self):
        self.ws.close()
