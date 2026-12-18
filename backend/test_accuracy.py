"""CLI script to evaluate VeriScan v3.0.0 accuracy on local image files."""

from pathlib import Path
import sys

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from services.detector import DeepfakeDetector, ImageValidationError  # noqa: E402


def _format_pct(value) -> str:
    if isinstance(value, (int, float)):
        return f"{value * 100:5.1f}%"
    return " skipped"


def main(argv: list[str]) -> int:
    if not argv:
        print("Usage: python backend/test_accuracy.py <image1> [image2 ...]")
        return 1

    paths = [Path(arg) for arg in argv]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        print(f"Error: file(s) not found: {', '.join(missing)}")
        return 1

    print("Loading VeriScan v3.0.0 models...")
    detector = DeepfakeDetector()

    header = f"{'Filename':<28} | {'Model A':>7} | {'Model B':>7} | {'Model C':>7} | {'Face':>8} | {'Final %':>7} | {'Verdict'}"
    print("\n" + header)
    print("-" * len(header))

    for path in paths:
        try:
            res = detector.analyze_image_bytes(
                raw_bytes=path.read_bytes(),
                filename=path.name,
                include_visuals=False,
            )
        except ImageValidationError as exc:
            print(f"{path.name:<28} | {'ERROR':>7} | {'-':>7} | {'-':>7} | {'-':>8} | {'-':>7} | {exc.detail}")
            continue

        td = res.get("technical_details") or {}
        name_col = path.name[:28]
        print(
            f"{name_col:<28} | "
            f"{_format_pct(td.get('model_a_ai_vs_human')):>7} | "
            f"{_format_pct(td.get('model_b_ai_df_real')):>7} | "
            f"{_format_pct(td.get('model_c_deepfake_full')):>7} | "
            f"{_format_pct(td.get('model_c_face_crop')):>8} | "
            f"{float(res['synthetic_probability']):6.2f}% | "
            f"{res['verdict']}"
        )

    print("")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
