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

"""Seed-aware protocol for existing MME-VLA policies (including pi05 baseline)."""
# History-memory policies encode each add_buffer batch in one compiled call, so every distinct
# batch length is a new compilation with its own autotuned kernels. Splitting batches into these
# sizes keeps the compiled shapes a closed set that one pinned autotune recording covers
# (avo_vla/tools/policy_numerics.py); the buffer stores frames one by one either way.
HISTORY_CHUNKS = (16, 8, 4, 2, 1)


def history_chunks(length):
    sizes = []
    for size in HISTORY_CHUNKS:
        while length >= size:
            sizes.append(size)
            length -= size
    return sizes


class SeededPolicyProtocol:
    def __init__(self, policy):
        self.policy = policy
        self.ready = False

    def dispatch(self, request):
        if request.get("reset"):
            seed = request.get("seed")
            if type(seed) is not int or not 0 <= seed < 2**32:
                raise ValueError("reset requires a uint32 seed")
            if not hasattr(self.policy, "_seed"):
                raise ValueError("Policy does not implement seeded reset")
            self.policy._seed = seed
            self.policy.reset()
            self.ready = True
            return {"reset_finished": True, "seed": seed}
        if not self.ready:
            raise ValueError("Reset with explicit seed before inference/history")
        if request.get("add_buffer"):
            start, sizes = 0, history_chunks(len(request["images"]))
            if len(request["state"]) != len(request["images"]):
                raise ValueError("History images/states must stay aligned")
            for size in sizes or [0]:
                chunk = request if not sizes else {**request, "images": request["images"][start:start + size],
                                                   "state": request["state"][start:start + size]}
                self.policy.add_buffer(chunk)
                start += size
            return {"add_buffer_finished": True}
        return self.policy.infer(request)

async def serve(policy, metadata, host, port, ready_file=None):
    import asyncio
    import json
    import os
    import websockets.asyncio.server
    from openpi_client import msgpack_numpy
    lock = asyncio.Lock()

    async def handler(ws):
        if lock.locked():
            await ws.close(code=1013, reason="One experiment connection per policy server")
            return
        async with lock:
            protocol = SeededPolicyProtocol(policy)
            packer = msgpack_numpy.Packer()
            await ws.send(packer.pack(metadata))
            async for raw in ws:
                try:
                    response = protocol.dispatch(msgpack_numpy.unpackb(raw))
                    await ws.send(packer.pack(response))
                except Exception as exc:
                    await ws.send(f"{type(exc).__name__}: {exc}")
                    await ws.close(code=1011)
                    return
    async with websockets.asyncio.server.serve(handler, host, port, compression=None, max_size=None, ping_interval=None) as server:
        if ready_file:
            # Report the port actually bound, so a launcher can pass port 0 instead of picking a
            # "free" port that another server on the node may bind first.
            bound = next(iter(server.sockets)).getsockname()[1]
            with open(f"{ready_file}.tmp", "w") as f:
                json.dump({"port": bound, "pid": os.getpid()}, f)
            os.replace(f"{ready_file}.tmp", ready_file)
        await server.serve_forever()
