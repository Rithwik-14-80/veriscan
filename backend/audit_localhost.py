"""Automated localhost security, health, parity, and stream audit script for VeriScan."""

import argparse
import io
import os
import sys

from PIL import Image
import requests


def _make_test_image_bytes(fmt: str = "PNG", size: tuple[int, int] = (320, 320)) -> bytes:
    img = Image.new("RGB", size, (115, 138, 126))
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit a running VeriScan local backend.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8001", help="Target backend base URL")
    parser.add_argument(
        "--token",
        default=os.getenv("VERISCAN_TEST_TOKEN", ""),
        help="Optional verified Firebase ID token to test /api/v1/analyze web-vs-extension parity",
    )
    args = parser.parse_args()
    base = args.base_url.rstrip("/")
    http = requests.Session()
    # Bypass system HTTP_PROXY/HTTPS_PROXY when auditing localhost/127.0.0.1 directly
    if "127.0.0.1" in base or "localhost" in base:
        http.trust_env = False
    results: list[tuple[str, bool, str]] = []

    def record(name: str, ok: bool, detail: str) -> None:
        results.append((name, ok, detail))
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {name}: {detail}")

    # 1. GET /health
    try:
        r = http.get(f"{base}/health", timeout=10)
        h = r.json() if r.ok else {}
        ok = (
            r.status_code == 200
            and h.get("status") == "ok"
            and h.get("model_ready") is True
            and h.get("logic_version") == "3.3.0"
            and bool(h.get("primary_model"))
            and h.get("face_detector_active") is True
        )
        record(
            "GET /health",
            ok,
            f"status={r.status_code}, version={h.get('logic_version')}, primary={h.get('primary_model')}, "
            f"fallback={h.get('fallback_active')}, face_detector={h.get('face_detector_backend')}",
        )
    except Exception as exc:
        record("GET /health", False, f"unreachable: {exc}")
        return 1

    # 2. Security Rejections
    big_payload = b"\x89PNG\r\n\x1a\n" + (b"\x00" * (10 * 1024 * 1024 + 64))
    r_big = http.post(
        f"{base}/api/v1/extension/analyze",
        files={"file": ("huge.png", big_payload, "image/png")},
        timeout=15,
    )
    record("Reject >10MB upload", r_big.status_code == 413, f"HTTP {r_big.status_code}")

    r_xss = http.post(
        f"{base}/api/v1/extension/analyze",
        files={"file": ("spoof.jpg", b"<html><script>alert(1)</script></html>", "image/jpeg")},
        timeout=10,
    )
    record("Reject spoofed HTML/XSS .jpg", r_xss.status_code in (400, 415), f"HTTP {r_xss.status_code}")

    r_prof = http.get(f"{base}/api/v1/user/profile", timeout=10)
    record("Block unauth GET /api/v1/user/profile", r_prof.status_code == 401, f"HTTP {r_prof.status_code}")

    r_del = http.delete(
        f"{base}/api/v1/user/account",
        headers={"X-Confirm-Delete": "DELETE"},
        timeout=10,
    )
    record("Block unauth DELETE /api/v1/user/account", r_del.status_code == 401, f"HTTP {r_del.status_code}")

    r_opt = http.options(
        f"{base}/api/v1/user/account",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "DELETE",
            "Access-Control-Request-Headers": "authorization,x-confirm-delete,content-type",
        },
        timeout=10,
    )
    allow_origin = r_opt.headers.get("access-control-allow-origin", "")
    allow_methods = r_opt.headers.get("access-control-allow-methods", "")
    allow_headers = (r_opt.headers.get("access-control-allow-headers") or "").lower()
    cors_ok = (
        r_opt.status_code == 200
        and allow_origin == "http://localhost:5173"
        and "DELETE" in allow_methods
        and "x-confirm-delete" in allow_headers
    )
    record(
        "CORS preflight DELETE /api/v1/user/account",
        cors_ok,
        f"HTTP {r_opt.status_code}, origin={allow_origin}, methods={allow_methods}",
    )

    # 3. Parity check (/api/v1/extension/analyze vs /api/v1/analyze)
    png_bytes = _make_test_image_bytes("PNG", (320, 320))
    r_ext = http.post(
        f"{base}/api/v1/extension/analyze",
        files={"file": ("parity.png", png_bytes, "image/png")},
        timeout=45,
    )
    ext_json = r_ext.json() if r_ext.ok else {}
    ext_td = ext_json.get("technical_details") or {}
    ext_ok = (
        r_ext.status_code == 200
        and ext_json.get("logic_version") == "3.3.0"
        and "final_score" in ext_td
        and "verdict_tier" in ext_json
    )
    record(
        "POST /api/v1/extension/analyze",
        ext_ok,
        f"HTTP {r_ext.status_code}, tier={ext_json.get('verdict_tier')}, final={ext_td.get('final_score')}",
    )

    if args.token:
        r_web = http.post(
            f"{base}/api/v1/analyze",
            headers={"Authorization": f"Bearer {args.token}"},
            files={"file": ("parity.png", png_bytes, "image/png")},
            timeout=45,
        )
        web_json = r_web.json() if r_web.ok else {}
        web_td = web_json.get("technical_details") or {}
        parity_ok = (
            r_web.status_code == 200
            and web_td.get("final_score") == ext_td.get("final_score")
            and web_json.get("verdict_tier") == ext_json.get("verdict_tier")
        )
        record(
            "Web vs Extension Parity",
            parity_ok,
            f"web=({web_json.get('verdict_tier')}, {web_td.get('final_score')}) vs "
            f"ext=({ext_json.get('verdict_tier')}, {ext_td.get('final_score')})",
        )
    else:
        r_web_unauth = http.post(
            f"{base}/api/v1/analyze",
            files={"file": ("parity.png", png_bytes, "image/png")},
            timeout=10,
        )
        record(
            "Block unauth POST /api/v1/analyze (pass --token for live web parity)",
            r_web_unauth.status_code == 401,
            f"HTTP {r_web_unauth.status_code}",
        )

    # 4. Live Call Guard stream endpoint check
    jpg_bytes = _make_test_image_bytes("JPEG", (320, 240))
    r_stream = http.post(
        f"{base}/api/v1/stream/analyze-frame",
        files={"file": ("frame.jpg", jpg_bytes, "image/jpeg")},
        timeout=30,
    )
    stream_json = r_stream.json() if r_stream.ok else {}
    stream_ok = (
        r_stream.status_code == 200
        and isinstance(stream_json.get("frame_score"), (int, float))
        and isinstance(stream_json.get("whole_score"), (int, float))
        and isinstance(stream_json.get("face_detected"), bool)
        and isinstance(stream_json.get("latency_ms"), int)
    )
    record(
        "POST /api/v1/stream/analyze-frame",
        stream_ok,
        f"HTTP {r_stream.status_code}, score={stream_json.get('frame_score')}, latency={stream_json.get('latency_ms')}ms",
    )

    failed = [r for r in results if not r[1]]
    print(f"\nAudit complete: {len(results) - len(failed)}/{len(results)} checks passed.")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
