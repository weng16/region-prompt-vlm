import argparse
import base64
import io
import json
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from PIL import Image

from infer import Reader
from pairs import ROOT, view


class Handler(BaseHTTPRequestHandler):
    def send(self, data, kind, code=200):
        self.send_response(code)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/sample.jpg":
            return self.send((ROOT / "sample.jpg").read_bytes(), "image/jpeg")
        if self.path != "/":
            return self.send_error(404)
        self.send((ROOT / "live.html").read_bytes(), "text/html")

    def do_POST(self):
        if (
            self.path != "/ask"
            or self.headers.get("Origin") != self.server.url
            or self.headers.get("Content-Type") != "application/json"
        ):
            return self.send_error(403)
        size = int(self.headers.get("Content-Length", 0))
        if not 0 < size < 8000000:
            return self.send_error(413)
        try:
            data = json.loads(self.rfile.read(size))
            raw = base64.b64decode(data["img"].split(",")[1], validate=True)
            im = Image.open(io.BytesIO(raw))
            if max(im.size) > 2048:
                raise ValueError("图像过大")
            im = im.convert("RGB")
            x, y, w, h = map(float, data["rect"])
            if not (0 <= x <= 1 and 0 <= y <= 1 and 0.01 <= w <= 1 and 0.01 <= h <= 1):
                raise ValueError("请重新框选目标")
            q = data["question"].strip()
            if not q or len(q) > 180 or "<" in q:
                raise ValueError("请输入简短问题")
            obj = ["", x, y, w, h]
            results = [self.server.reader.ask(view(im, obj, m), q) for m in ["box", "1"]]
            self.send(json.dumps(results).encode(), "application/json")
        except Exception as exc:
            print(exc)
            self.send(b"[]", "application/json", 400)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=ROOT / "model")
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--no-browser", action="store_true")
    args = p.parse_args()
    with HTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.reader = Reader(args.model)
        server.url = "http://127.0.0.1:" + str(server.server_port)
        print(server.url, flush=True)
        if not args.no_browser:
            webbrowser.open(server.url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
