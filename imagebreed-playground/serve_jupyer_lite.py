import argparse
import ssl
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from functools import partial

HOST = "0.0.0.0"
PORT = 8010

class JupyterLiteHandler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cross-Origin-Resource-Policy", "cross-origin")
        self.send_header("Access-Control-Allow-Origin", "*")
        super().end_headers()

def parse_args():
    parser = argparse.ArgumentParser(description="Serve a JupyterLite dist directory with required headers.")
    parser.add_argument("--dist-dir", default="dist", help="Directory containing built JupyterLite static files.")
    parser.add_argument("--host", default=HOST, help="Bind host.")
    parser.add_argument("--port", default=PORT, type=int, help="Bind port.")
    parser.add_argument("--ssl-certfile", default=None, help="Optional path to SSL certificate PEM file.")
    parser.add_argument("--ssl-keyfile", default=None, help="Optional path to SSL private key PEM file.")
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    if bool(args.ssl_certfile) != bool(args.ssl_keyfile):
        raise SystemExit("Both --ssl-certfile and --ssl-keyfile must be provided together.")
    handler = partial(JupyterLiteHandler, directory=args.dist_dir)
    server = ThreadingHTTPServer((args.host, args.port), handler)
    scheme = "http"
    if args.ssl_certfile and args.ssl_keyfile:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(certfile=args.ssl_certfile, keyfile=args.ssl_keyfile)
        server.socket = context.wrap_socket(server.socket, server_side=True)
        scheme = "https"
    print(f"Serving {args.dist_dir} on {scheme}://{args.host}:{args.port}")
    server.serve_forever()
