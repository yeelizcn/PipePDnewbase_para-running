"""两台服务器之间的分组 KV 对象传输；不要求共享目录或额外 Python 依赖。"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from urllib.parse import urlsplit, parse_qs

_KEY = re.compile(r"^[a-f0-9]{32}/[a-z0-9_-]+$")
PROTOCOL = "pd-grouped-v3"


def token_digest(tokens) -> str:
    """对 token ID 而非文本计算 KV 身份，避免模板差异造成错误命中。"""
    return hashlib.sha256(json.dumps(list(tokens), separators=(",", ":")).encode()).hexdigest()


def descriptor(namespace, token_ids, ranges, fingerprint, tp_size, *, token_start=0, history_identity=None):
    """精确描述传输的 token 前缀、层组及模型身份。"""
    if type(token_start) is not int or not 0 <= token_start < len(token_ids):
        raise ValueError("invalid KV token_start")
    if token_start and not history_identity:
        raise ValueError("incremental KV requires retained history identity")
    return {"namespace": namespace, "token_count": len(token_ids),
            "token_start": token_start, "history_identity": history_identity,
            "history_digest": token_digest(token_ids[:token_start]),
            "token_digest": token_digest(token_ids), "ranges": [list(x) for x in ranges],
            "fingerprint": fingerprint, "tp_size": tp_size, "protocol": PROTOCOL}


def object_key(desc, rank, group):
    return f'{desc["namespace"]}/rank{rank}_group{group}'


def ready_key(desc, rank):
    return f'{desc["namespace"]}/rank{rank}_ready'


def error_key(desc):
    return f'{desc["namespace"]}/error'


class KVHTTPClient:
    """带认证与超时的组传输客户端；GPU worker 在线程中调用这些阻塞方法。"""

    def __init__(self, url: str, token: str, timeout: float = 120):
        if not url.startswith(("http://", "https://")) or not token or timeout <= 0:
            raise ValueError("必须配置 KV URL、认证 token 和正超时")
        self.url, self.token, self.timeout = url.rstrip("/"), token.strip(), timeout

    def _request(self, method, path, data=None):
        request = Request(self.url + path, data=data, method=method,
                          headers={"Authorization": "Bearer " + self.token,
                                   "Content-Type": "application/octet-stream"})
        with urlopen(request, timeout=self.timeout) as response:
            return response.read()

    def put(self, key: str, data: bytes) -> None:
        self._request("PUT", "/objects/" + key, data)

    def get(self, key: str) -> bytes:
        return self._request("GET", "/objects/" + key)

    def wait_get(self, key: str) -> bytes:
        """One bounded long poll, awakened by atomic publication or producer failure."""
        try:
            return self._request("GET", "/objects/" + key +
                                 f"?wait_seconds={self.timeout * 0.9}")
        except HTTPError as exc:
            if exc.code == 408:
                raise TimeoutError(f"Timed out waiting for KV object {key}") from exc
            if exc.code == 424:
                raise RuntimeError(f"KV producer failed for {key}") from exc
            raise

    def put_json(self, key: str, value: dict) -> None:
        self.put(key, json.dumps(value, sort_keys=True).encode())

    def get_json(self, key: str) -> dict:
        return json.loads(self.get(key))

    def delete(self, namespace: str) -> None:
        self._request("DELETE", "/namespaces/" + namespace)

    def health(self) -> dict:
        return json.loads(self._request("GET", "/health"))


class KVHTTPServer(ThreadingHTTPServer):
    """D 节点上的本地 KV 暂存服务，原子发布每个完整层组。"""

    daemon_threads = True

    def __init__(self, address, root: Path, token: str,
                 max_object_bytes=256 * 1024 * 1024, max_total_bytes=32 * 1024**3):
        if not token.strip():
            raise ValueError("KV 服务必须设置认证 token")
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.token = token.strip()
        self.max_object_bytes, self.max_total_bytes = max_object_bytes, max_total_bytes
        self.lock = threading.Lock()
        self.published = threading.Condition(self.lock)
        self.reserved = 0
        self.active_writes = {}
        self.used = sum(p.stat().st_size for p in self.root.glob("*/*") if p.is_file())
        super().__init__(address, KVHandler)


class KVHandler(BaseHTTPRequestHandler):
    """只接受受控对象 key，拒绝目录穿越、不完整写入和重复对象覆盖。"""

    def handle(self):
        try:
            super().handle()
        except (ConnectionError, TimeoutError):
            # A bounded long-poll client may disconnect before the reply.
            pass

    def log_message(self, fmt, *args):
        # 不把 bearer token 或请求内容写入日志。
        pass

    def _authorized(self):
        self.connection.settimeout(120)
        if not hmac.compare_digest(self.headers.get("Authorization", ""),
                                   "Bearer " + self.server.token):
            self.send_error(401)
            return False
        return True

    def _reply(self, code, data=b""):
        self.send_response(code)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _path(self):
        url_path = urlsplit(self.path).path
        key = url_path.removeprefix("/objects/")
        if not url_path.startswith("/objects/") or not _KEY.fullmatch(key):
            self.send_error(400, "Invalid object key")
            return None
        return self.server.root / key

    def do_GET(self):
        if not self._authorized():
            return
        if self.path == "/health":
            self._reply(200, json.dumps({"protocol": PROTOCOL}).encode())
            return
        path = self._path()
        if path is None:
            return
        query = parse_qs(urlsplit(self.path).query)
        if "wait_seconds" in query:
            try:
                duration = float(query["wait_seconds"][0])
                if not 0 < duration <= 3600:
                    raise ValueError()
            except ValueError:
                self.send_error(400, "Invalid wait timeout")
                return
            deadline = time.monotonic() + duration
            with self.server.published:
                while True:
                    if (path.parent / "error").exists():
                        self.send_error(424, "KV producer failed")
                        return
                    if path.exists():
                        break
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        self.send_error(408, "KV publication timed out")
                        return
                    self.server.published.wait(remaining)
        try:
            with path.open("rb") as stream:
                self.send_response(200)
                self.send_header("Content-Length", str(os.fstat(stream.fileno()).st_size))
                self.end_headers()
                shutil.copyfileobj(stream, self.wfile)
        except FileNotFoundError:
            self.send_error(404)

    def do_PUT(self):
        if not self._authorized():
            return
        path = self._path()
        if path is None:
            return
        try:
            size = int(self.headers["Content-Length"])
            if not 0 < size <= self.server.max_object_bytes:
                raise ValueError()
        except (TypeError, ValueError):
            self.send_error(413)
            return
        with self.server.lock:
            if self.server.used + self.server.reserved + size > self.server.max_total_bytes:
                self.send_error(507)
                return
            self.server.reserved += size
            namespace = path.parent.name
            self.server.active_writes[namespace] = self.server.active_writes.get(namespace, 0) + 1
        temporary = None
        status = 201
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
                temporary = Path(stream.name)
                remaining = size
                while remaining:
                    chunk = self.rfile.read(min(1024 * 1024, remaining))
                    if not chunk:
                        raise ValueError("Incomplete body")
                    stream.write(chunk)
                    remaining -= len(chunk)
            with self.server.lock:
                if path.exists():
                    status = 409
                else:
                    os.replace(temporary, path)
                    self.server.used += size
                    self.server.published.notify_all()
        except (OSError, ValueError):
            status = 400
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
            with self.server.lock:
                self.server.reserved -= size
                self.server.active_writes[namespace] -= 1
                if not self.server.active_writes[namespace]:
                    del self.server.active_writes[namespace]

        # A client may immediately DELETE upon seeing the HTTP reply.
        if status == 201:
            self._reply(status)
        else:
            self.send_error(status, "Incomplete object" if status == 400 else "Object already published")

    def do_DELETE(self):
        if not self._authorized():
            return
        namespace = self.path.removeprefix("/namespaces/")
        if not self.path.startswith("/namespaces/") or not re.fullmatch("[a-f0-9]{32}", namespace):
            self.send_error(400)
            return
        with self.server.lock:
            if self.server.active_writes.get(namespace):
                self.send_error(409, "Namespace upload still in progress")
                return
            path = self.server.root / namespace
            if path.exists():
                size = sum(p.stat().st_size for p in path.iterdir() if p.is_file())
                shutil.rmtree(path)
                self.server.used -= size
        self._reply(204)


def main():
    """在 D 主机启动服务；root 是 D 本地目录，P 只通过网络访问。"""
    parser = argparse.ArgumentParser(description="分组 KV TCP/HTTP 暂存服务")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8100)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--max-total-gib", type=int, default=32)
    args = parser.parse_args()
    server = KVHTTPServer((args.host, args.port), args.root,
                          args.token_file.read_text().strip(),
                          max_total_bytes=args.max_total_gib * 1024**3)
    print(f"KV 服务监听 {args.host}:{server.server_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
