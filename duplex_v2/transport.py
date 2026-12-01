"""Reuse one private Slurm/SSH pipe per service across loopback HTTP requests."""
import asyncio
import base64
from contextlib import suppress
import json
import shlex


# Executed on the allocated node under the site's Python 3.6.
REMOTE = r"""
import base64, json, socket, sys, threading

ports = {18126, 18127, 18128, 18131}
port = int(sys.argv[1])
if port not in ports:
    raise ValueError("Unapproved loopback service")
channels = {}
lock = threading.Lock()
output = threading.Lock()

def emit(message):
    with output:
        print(json.dumps(message, separators=(",", ":")), flush=True)

def retire(identity, upstream, notify):
    with lock:
        if channels.get(identity) is not upstream:
            return
        del channels[identity]
    with upstream:
        try:
            upstream.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
    if notify:
        emit({"id": identity, "op": "close"})

def fetch(identity, upstream):
    try:
        while True:
            data = upstream.recv(32768)
            if not data:
                break
            emit({"id": identity, "data": base64.b64encode(data).decode("ascii")})
    except OSError:
        pass
    finally:
        retire(identity, upstream, True)

emit({"ready": True})
for line in sys.stdin:
    request = json.loads(line)
    if request.get("op") == "shutdown":
        break
    identity, op = request["id"], request["op"]
    if op == "open":
        try:
            upstream = socket.create_connection(("127.0.0.1", port), 3)
        except OSError:
            emit({"id": identity, "op": "close"})
            continue
        upstream.settimeout(45)
        with lock:
            channels[identity] = upstream
        threading.Thread(target=fetch, args=(identity, upstream), daemon=True).start()
        continue
    with lock:
        upstream = channels.get(identity)
    if upstream is None:
        continue
    if op == "close":
        retire(identity, upstream, False)
    elif op == "data":
        try:
            upstream.sendall(base64.b64decode(request["data"], validate=True))
        except OSError:
            retire(identity, upstream, True)
"""


class Relay:
    def __init__(self, process):
        self.process = process
        self.connections = {}
        self.next_id = 0
        self.lock = asyncio.Lock()
        self.server = None
        self.receiver = None
        self.clients = set()

    @property
    def sockets(self):
        return self.server.sockets

    async def _send(self, msg):
        data = json.dumps(msg, separators=(",", ":")).encode() + b"\n"
        async with self.lock:
            self.process.stdin.write(data)
            await self.process.stdin.drain()

    async def _accept(self, reader, writer):
        task = asyncio.current_task()
        self.clients.add(task)
        self.next_id += 1
        identity = self.next_id
        self.connections[identity] = writer
        try:
            await self._send({"id": identity, "op": "open"})
            while data := await reader.read(32768):
                await self._send({"id": identity, "op": "data",
                                  "data": base64.b64encode(data).decode("ascii")})
        except (OSError, RuntimeError):
            pass
        finally:
            self.connections.pop(identity, None)
            writer.close()
            with suppress(OSError, RuntimeError):
                await self._send({"id": identity, "op": "close"})
            self.clients.discard(task)

    async def _receive(self):
        try:
            while line := await self.process.stdout.readline():
                message = json.loads(line)
                writer = self.connections.get(message["id"])
                if writer is None or writer.is_closing():
                    continue
                if message.get("op") == "close":
                    writer.close()
                elif writer.transport.get_write_buffer_size() < 262144:
                    writer.write(base64.b64decode(message["data"], validate=True))
                else:
                    writer.close()
        finally:
            for writer in list(self.connections.values()):
                writer.close()

    def close(self):
        if self.server:
            self.server.close()
        if not self.process.stdin.is_closing():
            self.process.stdin.write(b'{"op":"shutdown"}\n')
        self.process.stdin.close()
        for writer in list(self.connections.values()):
            writer.close()

    async def wait_closed(self):
        if self.server:
            await self.server.wait_closed()
        if self.clients:
            await asyncio.gather(*self.clients, return_exceptions=True)
        try:
            await asyncio.wait_for(self.process.wait(), 4)
        except TimeoutError:
            with suppress(ProcessLookupError):
                self.process.terminate()
            await self.process.wait()
        if self.receiver:
            await asyncio.gather(self.receiver, return_exceptions=True)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        self.close()
        await self.wait_closed()


async def open_relay(command):
    process = await asyncio.create_subprocess_exec(
        *command, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL)
    relay = Relay(process)
    try:
        hello = await asyncio.wait_for(process.stdout.readline(), 40)
        if not hello or json.loads(hello) != {"ready": True}:
            raise ConnectionError("Allocated node relay did not come up")
        relay.server = await asyncio.start_server(relay._accept, "127.0.0.1", 0)
        relay.receiver = asyncio.create_task(relay._receive())
        return relay
    except BaseException:
        relay.close()
        await relay.wait_closed()
        raise


async def start_relay(job, remote_port=18126):
    if not isinstance(job, str) or not job.isascii() or not job.isdecimal():
        raise ValueError("Expected the existing Slurm job number")
    if remote_port not in {18126, 18127, 18128, 18131}:
        raise ValueError("Unapproved loopback service")
    remote = f"srun --overlap --jobid={job} -N1 -n1 -c1 python3 -u -c {shlex.quote(REMOTE)} {remote_port}"
    return await open_relay(["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=6",
                             "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=2",
                             "u6ada.aip2.isambard", remote])
