#!/usr/bin/env python3

from __future__ import annotations

import base64
import cgi
import html
import io
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from PIL import Image

from gemini_editor import DEFAULT_EDIT_PROMPT, guess_mime_type, make_transparent_window_png


HOST = "127.0.0.1"
PORT = 8000


def image_to_data_url(image_bytes: bytes, mime_type: str) -> str:
    encoded = base64.b64encode(image_bytes).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def pil_to_png_data_url(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return image_to_data_url(buffer.getvalue(), "image/png")


def render_page(
    *,
    original_data_url: str | None = None,
    result_data_url: str | None = None,
    guide_data_url: str | None = None,
    filename: str | None = None,
    detection_method: str | None = None,
    download_data_url: str | None = None,
    download_name: str | None = None,
    error_message: str | None = None,
) -> str:
    filename_html = html.escape(filename or "uploaded image")
    error_html = (
        f'<p class="notice error">{html.escape(error_message)}</p>' if error_message else ""
    )
    results_html = ""
    if original_data_url and result_data_url:
        guide_panel = ""
        if guide_data_url:
            guide_panel = f"""
            <figure class="panel">
              <figcaption>Gemini Marker Guide</figcaption>
              <img src="{guide_data_url}" alt="Gemini marker-color guide image" />
            </figure>
            """
        download_html = (
            f'<a class="download-link" href="{download_data_url}" download="{html.escape(download_name or "window_transparent.png")}">Download Transparent PNG</a>'
            if download_data_url
            else ""
        )
        results_html = f"""
        <section class="results">
          <div class="meta">
            <p><strong>File:</strong> {filename_html}</p>
            <p><strong>Method:</strong> {html.escape(detection_method or 'unknown')}</p>
            {download_html}
          </div>
          <div class="gallery">
            <figure class="panel">
              <figcaption>Original</figcaption>
              <img src="{original_data_url}" alt="Original upload" />
            </figure>
            <figure class="panel">
              <figcaption>Transparent Result Preview</figcaption>
              <img src="{result_data_url}" alt="Processed result" />
            </figure>
            {guide_panel}
          </div>
        </section>
        """

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Window Editor</title>
  <style>
    :root {{
      color-scheme: light;
      --bg: #f4efe7;
      --paper: #fffaf2;
      --ink: #1b1d1f;
      --muted: #5c625f;
      --accent: #0d8f4d;
      --accent-dark: #086b39;
      --border: #d8cfbf;
      --shadow: 0 20px 60px rgba(54, 42, 19, 0.12);
    }}
    * {{
      box-sizing: border-box;
    }}
    body {{
      margin: 0;
      font-family: Georgia, "Times New Roman", serif;
      color: var(--ink);
      background:
        radial-gradient(circle at top left, rgba(190, 219, 199, 0.7), transparent 32%),
        radial-gradient(circle at top right, rgba(253, 228, 179, 0.75), transparent 28%),
        linear-gradient(180deg, #f7f1e8 0%, var(--bg) 100%);
      min-height: 100vh;
    }}
    .page {{
      max-width: 1220px;
      margin: 0 auto;
      padding: 48px 20px 72px;
    }}
    .hero {{
      background: rgba(255, 250, 242, 0.82);
      border: 1px solid rgba(216, 207, 191, 0.9);
      border-radius: 28px;
      box-shadow: var(--shadow);
      padding: 32px;
      backdrop-filter: blur(8px);
    }}
    h1 {{
      margin: 0 0 8px;
      font-size: clamp(2.4rem, 5vw, 4.8rem);
      line-height: 0.95;
      letter-spacing: -0.04em;
      font-weight: 600;
    }}
    .subtitle {{
      margin: 0;
      max-width: 760px;
      color: var(--muted);
      font-size: 1.05rem;
      line-height: 1.6;
    }}
    form {{
      margin-top: 28px;
      display: flex;
      flex-wrap: wrap;
      gap: 14px;
      align-items: center;
    }}
    .file-input {{
      flex: 1 1 320px;
      background: white;
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 14px 16px;
      font-size: 1rem;
    }}
    button {{
      border: 0;
      border-radius: 16px;
      padding: 14px 22px;
      font-size: 1rem;
      font-weight: 600;
      background: linear-gradient(135deg, var(--accent) 0%, #36b86c 100%);
      color: white;
      cursor: pointer;
      min-height: 52px;
    }}
    button:hover {{
      background: linear-gradient(135deg, var(--accent-dark) 0%, var(--accent) 100%);
    }}
    .notice {{
      margin-top: 18px;
      padding: 14px 16px;
      border-radius: 14px;
      font-size: 0.98rem;
    }}
    .error {{
      background: #fff1ec;
      border: 1px solid #e9b8a5;
      color: #8a2f1d;
    }}
    .results {{
      margin-top: 28px;
    }}
    .meta {{
      display: flex;
      flex-wrap: wrap;
      gap: 18px;
      color: var(--muted);
      margin-bottom: 18px;
    }}
    .meta p {{
      margin: 0;
    }}
    .download-link {{
      color: var(--accent-dark);
      font-weight: 600;
      text-decoration: none;
    }}
    .gallery {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
      gap: 18px;
    }}
    .panel {{
      margin: 0;
      padding: 16px;
      background: var(--paper);
      border: 1px solid var(--border);
      border-radius: 22px;
      box-shadow: var(--shadow);
    }}
    figcaption {{
      margin-bottom: 12px;
      font-size: 0.95rem;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.08em;
    }}
    img {{
      display: block;
      width: 100%;
      height: auto;
      border-radius: 16px;
      border: 1px solid rgba(0, 0, 0, 0.07);
      background:
        linear-gradient(45deg, #ece8df 25%, transparent 25%),
        linear-gradient(-45deg, #ece8df 25%, transparent 25%),
        linear-gradient(45deg, transparent 75%, #ece8df 75%),
        linear-gradient(-45deg, transparent 75%, #ece8df 75%);
      background-size: 24px 24px;
      background-position: 0 0, 0 12px, 12px -12px, -12px 0;
    }}
    @media (max-width: 960px) {{
      .gallery {{
        grid-template-columns: 1fr;
      }}
      .hero {{
        padding: 24px;
      }}
    }}
  </style>
</head>
<body>
  <main class="page">
    <section class="hero">
      <h1>Window Editor</h1>
      <p class="subtitle">
        Upload an image and it will mark the exterior building window panes with an exact marker color, then turn only that glass transparent while keeping the window frames.
      </p>
      <form method="post" enctype="multipart/form-data">
        <input class="file-input" type="file" name="image" accept="image/*" required />
        <button type="submit">Process Image</button>
      </form>
      {error_html}
      {results_html}
    </section>
  </main>
</body>
</html>
"""


class WindowAppHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        self.respond_html(render_page())

    def do_POST(self) -> None:
        try:
            form = cgi.FieldStorage(
                fp=self.rfile,
                headers=self.headers,
                environ={
                    "REQUEST_METHOD": "POST",
                    "CONTENT_TYPE": self.headers.get("Content-Type", ""),
                },
            )
            file_item = form["image"] if "image" in form else None
            if file_item is None or not getattr(file_item, "file", None):
                self.respond_html(render_page(error_message="Please choose an image to upload."))
                return

            image_bytes = file_item.file.read()
            if not image_bytes:
                self.respond_html(render_page(error_message="The uploaded file was empty."))
                return

            result_image, guide_image, _ = make_transparent_window_png(image_bytes)
            method = "gemini-guided transparency mask"

            original_data_url = image_to_data_url(image_bytes, guess_mime_type(image_bytes))
            result_png_buffer = io.BytesIO()
            result_image.save(result_png_buffer, format="PNG")
            result_png_bytes = result_png_buffer.getvalue()
            result_data_url = image_to_data_url(result_png_bytes, "image/png")
            guide_data_url = pil_to_png_data_url(guide_image)
            download_name = "window_panes_transparent.png"
            self.respond_html(
                render_page(
                    original_data_url=original_data_url,
                    result_data_url=result_data_url,
                    guide_data_url=guide_data_url,
                    filename=getattr(file_item, "filename", "uploaded image"),
                    detection_method=method,
                    download_data_url=result_data_url,
                    download_name=download_name,
                )
            )
        except Exception as exc:
            self.respond_html(render_page(error_message=f"Could not process image: {exc}"))

    def respond_html(self, body: str) -> None:
        data = body.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: object) -> None:
        return


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), WindowAppHandler)
    print(f"Serving window editor at http://{HOST}:{PORT}")
    server.serve_forever()


if __name__ == "__main__":
    main()
