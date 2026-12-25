"""Functional synthetic upstream. This does not run an LLM or reproduce load capacity."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        if not 0 <= length <= 2 * 1024 * 1024:
            self.send_error(413)
            return
        self.rfile.read(length)
        data = b'{"synthetic":true}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *_args):
        pass

if __name__ == "__main__":
    ThreadingHTTPServer(("", 9000), Handler).serve_forever()
