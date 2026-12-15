from __future__ import annotations

import socket
import time
import urllib.request

import webview

from app import OUTPUT_DIR, app


HOST = "127.0.0.1"
PORT = 7860
URL = f"http://{HOST}:{PORT}"


def port_is_available() -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        return sock.connect_ex((HOST, PORT)) != 0


def wait_for_server(timeout: float = 30.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(URL, timeout=1):
                return
        except Exception:
            time.sleep(0.2)
    raise RuntimeError("The local Airfoil Designer server did not start.")


def main() -> None:
    if not port_is_available():
        raise RuntimeError(
            f"Port {PORT} is already in use. Close any existing Airfoil Designer "
            "window or terminal and try again."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    app.queue(default_concurrency_limit=1).launch(
        server_name=HOST,
        server_port=PORT,
        inbrowser=False,
        share=False,
        quiet=True,
        prevent_thread_lock=True,
        show_error=True,
        show_api=False,
        allowed_paths=[str(OUTPUT_DIR)],
    )
    wait_for_server()

    # Downloads are disabled by default in pywebview. Enable them so Gradio's
    # file-output links work inside the native Edge WebView2 window.
    webview.settings["ALLOW_DOWNLOADS"] = True
    webview.create_window(
        "LAM Airfoil Prediction App",
        URL,
        width=1400,
        height=900,
        min_size=(1000, 700),
        resizable=True,
    )
    try:
        webview.start(gui="edgechromium", debug=False)
    finally:
        app.close()


if __name__ == "__main__":
    main()
