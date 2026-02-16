#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
from pathlib import Path


GROUP_HTML_REL = Path("plots/umap3d_interactive_by_group.html")
DIST_HTML_REL = Path("plots/umap3d_interactive_nn_distance.html")
PREVIEW_DIR_REL = Path("plots/umap3d_previews")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare GitHub Pages static files for interactive UMAP preview."
    )
    parser.add_argument(
        "--eval-dir",
        type=str,
        required=True,
        help="Evaluation directory containing plots/umap3d_interactive*.html",
    )
    parser.add_argument(
        "--docs-dir",
        type=str,
        default="docs",
        help="Destination docs directory served by GitHub Pages.",
    )
    parser.add_argument(
        "--site-subdir",
        type=str,
        default="embedding_preview",
        help="Subdirectory created under docs/ (e.g. docs/embedding_preview).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing docs/<site-subdir> directory if it exists.",
    )
    parser.add_argument(
        "--skip-distance-html",
        action="store_true",
        help="Do not include the distance-colored interactive UMAP page.",
    )
    parser.add_argument(
        "--github-user",
        type=str,
        default=None,
        help="Optional GitHub username for printing the final URL.",
    )
    parser.add_argument(
        "--repo-name",
        type=str,
        default=None,
        help="Optional repository name for printing the final URL.",
    )
    return parser.parse_args()


def _copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _copy_preview_dir(src_dir: Path, dst_dir: Path) -> int:
    if not src_dir.exists():
        return 0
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


def _write_index_html(out_file: Path, include_distance: bool) -> None:
    tabs = """
    <a class="tab" href="plots/umap3d_interactive_by_group.html" target="preview_frame">By Group</a>
"""
    if include_distance:
        tabs += """
    <a class="tab" href="plots/umap3d_interactive_nn_distance.html" target="preview_frame">By Distance</a>
"""

    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Morphospace UMAP Preview</title>
  <style>
    body {{
      margin: 0;
      font-family: "IBM Plex Sans", "Segoe UI", sans-serif;
      background: #f4f6fa;
      color: #1c2530;
    }}
    .wrap {{
      max-width: 1200px;
      margin: 0 auto;
      padding: 16px;
    }}
    h1 {{
      margin: 0 0 6px 0;
      font-size: 22px;
    }}
    p {{
      margin: 0 0 12px 0;
      color: #5a6778;
      font-size: 14px;
    }}
    .tabs {{
      display: flex;
      gap: 8px;
      margin-bottom: 10px;
      flex-wrap: wrap;
    }}
    .tab {{
      text-decoration: none;
      color: #102a43;
      background: #e6eef7;
      border: 1px solid #c9d8e8;
      border-radius: 8px;
      padding: 8px 12px;
      font-weight: 600;
      font-size: 13px;
    }}
    .frame {{
      width: 100%;
      height: 84vh;
      border: 1px solid #c9d8e8;
      border-radius: 10px;
      background: #fff;
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>Morphospace Embedding Preview</h1>
    <p>Interactive UMAP view. Click a point to inspect artifact metadata and point-cloud thumbnail.</p>
    <div class="tabs">
{tabs}
    </div>
    <iframe
      class="frame"
      name="preview_frame"
      src="plots/umap3d_interactive_by_group.html"
      loading="lazy"
      referrerpolicy="no-referrer">
    </iframe>
  </div>
</body>
</html>
"""
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(html, encoding="utf-8")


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
        print(f"[warn] distance page missing, skipping: {dist_html}")
        include_distance = False

    docs_dir = Path(args.docs_dir).resolve()
    target_dir = docs_dir / args.site_subdir
    target_plots = target_dir / "plots"

    if target_dir.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"Target already exists: {target_dir}. Re-run with --overwrite."
            )
        shutil.rmtree(target_dir)

    _copy_file(group_html, target_plots / GROUP_HTML_REL.name)
    if include_distance:
        _copy_file(dist_html, target_plots / DIST_HTML_REL.name)

    copied_previews = _copy_preview_dir(
        src_dir=eval_dir / PREVIEW_DIR_REL,
        dst_dir=target_plots / PREVIEW_DIR_REL.name,
    )
    _write_index_html(out_file=target_dir / "index.html", include_distance=include_distance)

    print("[done] GitHub Pages preview prepared")
    print(f"[done] site_dir: {target_dir}")
    print(f"[done] html_pages: {1 + int(include_distance)}")
    print(f"[done] preview_images: {copied_previews}")
    print("")
    print("Next steps:")
    print("1) Commit and push the docs/ directory.")
    print("2) In GitHub repo settings: Pages -> Deploy from branch -> main /docs.")
    print(f"3) Open: /{args.site_subdir}/")

    if args.github_user and args.repo_name:
        url = f"https://{args.github_user}.github.io/{args.repo_name}/{args.site_subdir}/"
        print(f"4) Expected URL: {url}")


if __name__ == "__main__":
    main()

