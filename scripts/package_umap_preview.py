#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
import shutil
import tempfile
import zipfile
from pathlib import Path


GROUP_HTML_REL = Path("plots/umap3d_interactive_by_group.html")
DIST_HTML_REL = Path("plots/umap3d_interactive_nn_distance.html")
PREVIEW_DIR_REL = Path("plots/umap3d_previews")

CDN_PLOTLY_RE = re.compile(
    r'<script[^>]+src="https://cdn\.plot\.ly/plotly[^"]+"[^>]*></script>',
    flags=re.IGNORECASE,
)
PREVIEW_REF_RE = re.compile(r"umap3d_previews/")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Package interactive UMAP preview outputs into a minimal shareable ZIP."
    )
    parser.add_argument(
        "--eval-dir",
        type=str,
        required=True,
        help="Evaluation output directory containing plots/umap3d_interactive*.html.",
    )
    parser.add_argument(
        "--output-zip",
        type=str,
        default=None,
        help="Output ZIP path (default: <eval-dir>/umap_preview_bundle.zip).",
    )
    parser.add_argument(
        "--bundle-name",
        type=str,
        default=None,
        help="Top-level folder name inside ZIP (default: <eval-dir-name>_umap_preview).",
    )
    parser.add_argument(
        "--skip-distance-html",
        action="store_true",
        help="Do not include plots/umap3d_interactive_nn_distance.html.",
    )
    parser.add_argument(
        "--no-inline-plotly-js",
        action="store_true",
        help="Keep CDN Plotly script URLs in HTML (requires internet on recipient side).",
    )
    return parser.parse_args()


def _load_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _inline_plotly_js(html_text: str) -> str:
    if not CDN_PLOTLY_RE.search(html_text):
        return html_text

    try:
        from plotly.offline.offline import get_plotlyjs
    except Exception as exc:
        raise RuntimeError(
            "Could not import Plotly JS for inlining. Re-run with --no-inline-plotly-js or install plotly."
        ) from exc

    plotly_js = get_plotlyjs()
    inline_tag = f"<script>{plotly_js}</script>"
    return CDN_PLOTLY_RE.sub(lambda _m: inline_tag, html_text, count=1)


def _copy_preview_dir(src_dir: Path, dst_dir: Path) -> int:
    if not src_dir.exists():
        return 0

    dst_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    for src in src_dir.rglob("*"):
        if not src.is_file():
            continue
        rel = src.relative_to(src_dir)
        dst = dst_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied += 1
    return copied


def _add_dir_to_zip(zip_file: Path, root_dir: Path) -> None:
    with zipfile.ZipFile(zip_file, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(root_dir.rglob("*")):
            if not path.is_file():
                continue
            arcname = Path(root_dir.name) / path.relative_to(root_dir)
            zf.write(path, arcname=str(arcname))


def main() -> None:
    args = parse_args()
    eval_dir = Path(args.eval_dir).resolve()
    if not eval_dir.exists():
        raise FileNotFoundError(f"Evaluation directory not found: {eval_dir}")

    group_html = eval_dir / GROUP_HTML_REL
    if not group_html.exists():
        raise FileNotFoundError(f"Required file not found: {group_html}")

    include_distance = not args.skip_distance_html
    dist_html = eval_dir / DIST_HTML_REL
    if include_distance and not dist_html.exists():
        print(f"[warn] distance HTML not found, skipping: {dist_html}")
        include_distance = False

    preview_dir = eval_dir / PREVIEW_DIR_REL

    bundle_name = args.bundle_name or f"{eval_dir.name}_umap_preview"
    output_zip = Path(args.output_zip) if args.output_zip else (eval_dir / "umap_preview_bundle.zip")
    output_zip = output_zip.resolve()
    output_zip.parent.mkdir(parents=True, exist_ok=True)

    html_sources = [group_html]
    if include_distance:
        html_sources.append(dist_html)

    with tempfile.TemporaryDirectory(prefix="umap_preview_pkg_") as tmpdir:
        tmp_root = Path(tmpdir) / bundle_name
        tmp_root.mkdir(parents=True, exist_ok=True)

        requires_previews = False
        for src_html in html_sources:
            html_text = _load_text(src_html)
            if PREVIEW_REF_RE.search(html_text):
                requires_previews = True
            if not args.no_inline_plotly_js:
                html_text = _inline_plotly_js(html_text)

            rel = src_html.relative_to(eval_dir)
            _write_text(tmp_root / rel, html_text)

        copied_previews = _copy_preview_dir(preview_dir, tmp_root / PREVIEW_DIR_REL)

        if requires_previews and copied_previews == 0:
            raise FileNotFoundError(
                f"HTML references {PREVIEW_DIR_REL}/ but no preview files were found under: {preview_dir}"
            )

        _add_dir_to_zip(output_zip, tmp_root)

    zip_size_mb = output_zip.stat().st_size / (1024.0 * 1024.0)
    print("[done] packaged UMAP preview bundle")
    print(f"[done] zip: {output_zip}")
    print(f"[done] size_mb: {zip_size_mb:.2f}")
    print(f"[done] included_html: {len(html_sources)}")
    print(f"[done] included_preview_images: {copied_previews}")
    print("")
    print("Share this ZIP, then recipients can run:")
    print(f"  unzip {output_zip.name}")
    print(f"  cd {bundle_name}")
    print("  python -m http.server 8000")
    print("Open:")
    print("  http://localhost:8000/plots/umap3d_interactive_by_group.html")


if __name__ == "__main__":
    main()
