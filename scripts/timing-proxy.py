#!/usr/bin/env python3
"""Pass-through OpenAI proxy that records per-request timing, for engine-agnostic prefill/decode measurement.

Point a client (pi, curl, ...) at this proxy instead of the engine. Every /chat/completions request is forwarded
unchanged except that streaming requests get stream_options.include_usage so the engine reports token counts. One
JSON line per request goes to --out:

  t_start (epoch s), ttft_s (request sent -> first generated token), decode_s (first -> last token),
  prompt_tokens, cached_tokens, completion_tokens, chunks, status, error

Prefill speed is then (prompt_tokens - cached_tokens) / ttft_s and decode speed (completion_tokens - 1) / decode_s,
measured the same way for every engine. Binds an ephemeral port when --port 0 and writes it to --port-file.
"""
import argparse
import http.client
import json
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers",
       "transfer-encoding", "upgrade", "content-length", "content-encoding"}

ap = argparse.ArgumentParser()
ap.add_argument("--upstream", required=True, help="engine origin, e.g. http://127.0.0.1:8000")
ap.add_argument("--out", required=True)
ap.add_argument("--port", type=int, default=0)
ap.add_argument("--port-file")
ap.add_argument("--timeout", type=float, default=7200)
args = ap.parse_args()
up = urllib.parse.urlparse(args.upstream)
lock = threading.Lock()
out = open(args.out, "a", buffering=1)


def record(rec):
    with lock:
        out.write(json.dumps(rec) + "\n")


def usage_fields(usage):
    usage = usage or {}
    details = usage.get("prompt_tokens_details") or {}
    return {"prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
            "cached_tokens": details.get("cached_tokens", usage.get("cached_tokens"))}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _headers(self, length=None):
        h = {k: v for k, v in self.headers.items() if k.lower() not in HOP and k.lower() not in ("host", "accept-encoding")}
        h["Accept-Encoding"] = "identity"
        if length is not None:
            h["Content-Length"] = str(length)
        return h

    def _connect(self):
        return http.client.HTTPConnection(up.hostname, up.port, timeout=args.timeout)

    def do_GET(self):
        conn = self._connect()
        try:
            conn.request("GET", self.path, headers=self._headers())
            r = conn.getresponse()
            data = r.read()
            self.send_response(r.status)
            for k, v in r.getheaders():
                if k.lower() not in HOP:
                    self.send_header(k, v)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except Exception as e:  # noqa: BLE001
            self.send_error(502, str(e))
        finally:
            conn.close()

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        epoch0, p0 = time.time(), time.perf_counter()
        rec = {"path": self.path, "t_start": epoch0}
        stream = False
        if self.path.endswith("/chat/completions"):
            try:
                body = json.loads(raw)
                stream = bool(body.get("stream"))
                if stream:
                    body.setdefault("stream_options", {}).setdefault("include_usage", True)
                rec["max_tokens"] = body.get("max_tokens")
                raw = json.dumps(body).encode()
            except Exception:  # noqa: BLE001
                pass
        conn = self._connect()
        try:
            conn.request("POST", self.path, raw, self._headers(len(raw)))
            r = conn.getresponse()
        except Exception as e:  # noqa: BLE001
            rec.update(status=502, error=f"{type(e).__name__}: {e}")
            record(rec)
            conn.close()
            self.send_error(502, str(e))
            return
        rec["status"] = r.status
        try:
            if "text/event-stream" in (r.getheader("Content-Type") or ""):
                self.send_response(r.status)
                for k, v in r.getheaders():
                    if k.lower() not in HOP:
                        self.send_header(k, v)
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                first = last = None
                chunks = 0
                usage = {}
                while True:
                    line = r.readline()
                    if not line:
                        break
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(line), line))
                    self.wfile.flush()
                    s = line.strip()
                    if s.startswith(b"data:") and s != b"data: [DONE]":
                        try:
                            ev = json.loads(s[5:])
                        except ValueError:
                            continue
                        if ev.get("usage"):
                            usage = ev["usage"]
                        for ch in ev.get("choices") or []:
                            d = ch.get("delta") or {}
                            if d.get("content") or d.get("reasoning_content") or d.get("reasoning") or d.get("tool_calls"):
                                now = time.perf_counter()
                                first = first or now
                                last = now
                                chunks += 1
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
                rec.update(usage_fields(usage), chunks=chunks,
                           ttft_s=(first - p0) if first else None,
                           decode_s=(last - first) if first else None)
            else:
                data = r.read()
                self.send_response(r.status)
                for k, v in r.getheaders():
                    if k.lower() not in HOP:
                        self.send_header(k, v)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                try:
                    rec.update(usage_fields(json.loads(data).get("usage")))
                except Exception:  # noqa: BLE001
                    pass
                rec["total_s"] = time.perf_counter() - p0
        except (BrokenPipeError, ConnectionResetError):
            rec["client_disconnected"] = True
        except Exception as e:  # noqa: BLE001
            rec["error"] = f"{type(e).__name__}: {e}"
        finally:
            conn.close()
            record(rec)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 32


srv = Server(("127.0.0.1", args.port), Handler)
if args.port_file:
    open(args.port_file, "w").write(str(srv.server_address[1]))
print(f"timing proxy on 127.0.0.1:{srv.server_address[1]} -> {args.upstream}", file=sys.stderr, flush=True)
try:
    srv.serve_forever()
except KeyboardInterrupt:
    pass
