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

    print(f"Loading VeriScan v3.3.0 models...")
    detector = DeepfakeDetector()
    print(f"Active primary model: {detector.primary_model_id}")

    header = f"{'Filename':<26} | {'Stage':<18} | {'Prim':>6} | {'Sec':>6} | {'FaceV2':>6} | {'FaceV1':>6} | {'BG':>7} | {'Final %':>7} | {'Tier'}"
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
            print(f"{path.name:<26} | {'error':<18} | {'-':>6} | {'-':>6} | {'-':>6} | {'-':>6} | {'-':>7} | {'-':>7} | {exc.detail}")
            continue

        td = res.get("technical_details") or {}
        name_col = path.name[:26]
        stage_col = str(td.get("stage_exited") or "-")[:18]
        v2_col = _format_pct(td.get("p_face_v2")) if isinstance(td.get("p_face_v2"), (int, float)) else "skip"
        v1_col = _format_pct(td.get("p_face_v1")) if isinstance(td.get("p_face_v1"), (int, float)) else "skip"
        bg_col = _format_pct(td.get("bg_ai_score")) if isinstance(td.get("bg_ai_score"), (int, float)) else "skip"
        tier_col = str(res.get("verdict_tier") or "-")
        print(
            f"{name_col:<26} | "
            f"{stage_col:<18} | "
            f"{_format_pct(td.get('p_primary')):>6} | "
            f"{_format_pct(td.get('p_secondary')):>6} | "
            f"{v2_col:>6} | "
            f"{v1_col:>6} | "
            f"{bg_col:>7} | "
            f"{float(res['synthetic_probability']):6.2f}% | "
            f"{tier_col}"
        )

    print("")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
