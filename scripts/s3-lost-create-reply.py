"""Forward one disposable loopback S3 PUT and drop its successful reply."""
import argparse
import http.client
import http.server
import socket
from pathlib import Path
from urllib.parse import urlsplit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("upstream")
    parser.add_argument("address_file", type=Path)
    parser.add_argument("accepted_file", type=Path)
    args = parser.parse_args()
    upstream = urlsplit(args.upstream)
    if upstream.scheme != "http" or upstream.hostname != "127.0.0.1" or not upstream.port:
        parser.error("the fault fixture requires a disposable loopback server")

    class Relay(http.server.BaseHTTPRequestHandler):
        def do_PUT(self):
            if args.accepted_file.exists():
                self.send_error(400, "reply already lost")
                return
            length = int(self.headers.get("Content-Length", "-1"))
            if not 0 <= length <= 1024 * 1024:
                self.send_error(400, "fixture body length outside budget")
                return
            body = self.rfile.read(length)
            conn = http.client.HTTPConnection(upstream.hostname, upstream.port, timeout=5)
            try:
                # Keep the signed Host and content headers exactly as received.
                conn.request("PUT", self.path, body, dict(self.headers))
                response = conn.getresponse()
                if not 200 <= response.status < 300:
                    self.send_error(502, "upstream did not confirm the conditional create")
                    return
                args.accepted_file.write_text(str(response.status), encoding="ascii")
            finally:
                conn.close()
            self.close_connection = True
            self.connection.shutdown(socket.SHUT_RDWR)

        def log_message(self, *args):
            pass

    with http.server.HTTPServer(("127.0.0.1", 0), Relay) as server:
        args.address_file.write_text(f"http://127.0.0.1:{server.server_port}", encoding="ascii")
        server.serve_forever()


if __name__ == "__main__":
    main()
