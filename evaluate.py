from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from morphospace_vae.evaluation import (
    attach_umap_pointcloud_previews,
    build_umap_preview_dataframe,
    build_dataset_loader,
    compute_umap_3d_embeddings,
    compute_empirical_synthetic_proximity,
    evaluate_dataset,
    infer_default_metrics_csv,
    load_model_from_checkpoint,
    make_cache_dir,
    plot_empirical_group_proximity_boxplot,
    plot_error_distribution_comparison,
    plot_error_histogram,
    plot_latent_pca,
    plot_latent_pca_comparison,
    plot_latent_pca_comparison_by_group,
    plot_nn_distance_comparison,
    plot_umap_3d_empirical_only,
    plot_umap_3d_preview,
    plot_training_curves,
    run_factor_recovery,
    save_interactive_umap_3d_distance_html,
    save_interactive_umap_3d_html,
    save_embeddings_and_errors,
    save_interpolation_artifacts,
    save_json,
    save_reconstruction_gallery,
    summarize_errors,
    write_markdown_summary,
)
from morphospace_vae.utils import resolve_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Comprehensive morphospace evaluation (quantitative + visual diagnostics)."
    )
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to trained checkpoint (*.pt).")
    parser.add_argument("--synthetic-val-dir", type=str, required=True, help="Held-out synthetic STL directory.")
    parser.add_argument("--synthetic-train-dir", type=str, default=None, help="Synthetic train STL directory (needed for factor recovery training).")
    parser.add_argument("--empirical-dir", type=str, default=None, help="Optional empirical STL directory.")
    parser.add_argument("--output-dir", type=str, required=True, help="Output directory for evaluation artifacts.")

    parser.add_argument("--train-metrics-csv", type=str, default=None, help="Optional metrics.csv path. Defaults to run-local metrics next to checkpoint.")

    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--embedding-mode", choices=["mu", "sample"], default="mu")
    parser.add_argument("--num-points", type=int, default=None, help="Override checkpoint point count for evaluation sampling.")
    parser.add_argument("--chamfer-chunk-size", type=int, default=1024)

    parser.add_argument("--center", action="store_true")
    parser.add_argument("--unit-sphere-norm", action="store_true")
    parser.add_argument("--cache-pointclouds", action="store_true")
    parser.add_argument("--cache-dir", type=str, default=None)

    parser.add_argument("--num-best-vis", type=int, default=4)
    parser.add_argument("--num-worst-vis", type=int, default=4)
    parser.add_argument("--num-random-vis", type=int, default=4)
    parser.add_argument("--vis-max-points", type=int, default=5000)

    parser.add_argument("--interp-source", choices=["synthetic", "empirical"], default="synthetic")
    parser.add_argument("--interp-file-a", type=str, default=None, help="Optional artifact path (relative to chosen source) for interpolation start.")
    parser.add_argument("--interp-file-b", type=str, default=None, help="Optional artifact path (relative to chosen source) for interpolation end.")
    parser.add_argument("--interp-steps", type=int, default=20)

    parser.add_argument(
        "--disable-umap-3d",
        action="store_true",
        help="Disable 3D UMAP preview for empirical-vs-synthetic latent inspection.",
    )
    parser.add_argument("--umap-max-synth", type=int, default=2500, help="Max synthetic points used in joint UMAP fit.")
    parser.add_argument("--umap-max-empirical", type=int, default=1200, help="Max empirical points used in joint UMAP fit.")
    parser.add_argument("--umap-n-neighbors", type=int, default=40)
    parser.add_argument("--umap-min-dist", type=float, default=0.05)
    parser.add_argument("--umap-metric", type=str, default="euclidean")
    parser.add_argument("--umap-random-state", type=int, default=42)
    parser.add_argument(
        "--disable-umap-click-preview",
        action="store_true",
        help="Disable click-to-preview point-cloud thumbnails in interactive UMAP HTML.",
    )
    parser.add_argument(
        "--umap-preview-max-points",
        type=int,
        default=2048,
        help="Max points used when rendering each clicked-preview thumbnail.",
    )
    parser.add_argument(
        "--umap-preview-size-px",
        type=int,
        default=320,
        help="Pixel size (square) of each click-preview thumbnail image.",
    )

    parser.add_argument("--params-csv", type=str, default=None, help="Optional CSV with true synthetic generator parameters.")
    parser.add_argument("--params-key-col", type=str, default="artifact_path", help="Column in params CSV identifying artifact IDs/filenames.")
    parser.add_argument("--param-columns", type=str, nargs="*", default=None, help="Specific parameter columns to predict. Default: all numeric columns (except key).")
    parser.add_argument("--factor-reg-alpha", type=float, default=1.0)

    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _evaluate_split(
    split_name: str,
    data_dir: str,
    model,
    device,
    args,
    output_root: Path,
    cache_root: Path | None,
    store_clouds: bool,
):
    print(f"[eval] {split_name}: loading dataset from {data_dir}")
    cache_dir = make_cache_dir(
        enabled=args.cache_pointclouds,
        data_dir=data_dir,
        cache_root=(cache_root / split_name if cache_root is not None else None),
    )

    dataset, loader = build_dataset_loader(
        data_dir=data_dir,
        num_points=model.num_points,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=device,
        center=args.center,
        unit_sphere_norm=args.unit_sphere_norm,
        cache_dir=cache_dir,
    )
    result = evaluate_dataset(
        model=model,
        loader=loader,
        data_root=Path(data_dir),
        device=device,
        embedding_mode=args.embedding_mode,
        chamfer_chunk_size=args.chamfer_chunk_size,
        store_cloud_pairs=store_clouds,
    )

    split_out = output_root / split_name
    save_embeddings_and_errors(result=result, output_dir=split_out)
    plot_error_histogram(
        result.errors_df,
        out_path=output_root / "plots" / f"{split_name}_recon_hist.png",
        title=f"{split_name}: Reconstruction Error Histogram",
    )
    merged_for_color = result.embeddings_df.merge(result.errors_df, on="artifact_path", how="left")
    plot_latent_pca(
        embeddings_df=result.embeddings_df,
        out_path=output_root / "plots" / f"{split_name}_latent_pca.png",
        title=f"{split_name}: Latent PCA",
        color_values=merged_for_color["chamfer"].to_numpy(dtype=float),
        color_label="Chamfer",
    )

    selected = []
    if store_clouds:
        selected = save_reconstruction_gallery(
            result=result,
            output_dir=output_root / "visual" / f"recon_{split_name}",
            num_best=args.num_best_vis,
            num_worst=args.num_worst_vis,
            num_random=args.num_random_vis,
            max_points=args.vis_max_points,
            seed=args.seed,
        )

    summary = summarize_errors(result.errors_df)
    summary["selected_visual_examples"] = selected
    return result, summary


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "plots").mkdir(parents=True, exist_ok=True)

    device = resolve_device(args.device)
    model = load_model_from_checkpoint(
        checkpoint_path=args.checkpoint,
        device=device,
        num_points_override=args.num_points,
    )

    cache_root = Path(args.cache_dir) if args.cache_dir else None

    report: dict = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "device": str(device),
        "num_points": int(model.num_points),
        "embedding_mode": args.embedding_mode,
    }

    metrics_csv = Path(args.train_metrics_csv) if args.train_metrics_csv else infer_default_metrics_csv(args.checkpoint)
    if metrics_csv.exists():
        print(f"[eval] training curves from {metrics_csv}")
        report["training"] = plot_training_curves(metrics_csv, output_root / "plots" / "training_curves.png")
    else:
        print(f"[eval] training metrics not found at {metrics_csv}, skipping training curves")

    synthetic_val_result, synth_val_summary = _evaluate_split(
        split_name="synthetic_val",
        data_dir=args.synthetic_val_dir,
        model=model,
        device=device,
        args=args,
        output_root=output_root,
        cache_root=cache_root,
        store_clouds=True,
    )
    report["synthetic_val"] = synth_val_summary

    synthetic_train_result = None
    if args.synthetic_train_dir:
        synthetic_train_result, synth_train_summary = _evaluate_split(
            split_name="synthetic_train",
            data_dir=args.synthetic_train_dir,
            model=model,
            device=device,
            args=args,
            output_root=output_root,
            cache_root=cache_root,
            store_clouds=False,
        )
        report["synthetic_train"] = synth_train_summary

    if args.params_csv:
        if synthetic_train_result is None:
            raise ValueError("--params-csv requires --synthetic-train-dir for factor recovery training split.")

        print("[eval] factor recovery regression")
        factor_summary = run_factor_recovery(
            train_embeddings_df=synthetic_train_result.embeddings_df,
            val_embeddings_df=synthetic_val_result.embeddings_df,
            params_csv=args.params_csv,
            params_key_col=args.params_key_col,
            param_columns=args.param_columns,
            alpha=args.factor_reg_alpha,
            out_dir=output_root / "factor_recovery",
        )
        report["factor_recovery"] = factor_summary

    empirical_result = None
    if args.empirical_dir:
        empirical_result, empirical_summary = _evaluate_split(
            split_name="empirical",
            data_dir=args.empirical_dir,
            model=model,
            device=device,
            args=args,
            output_root=output_root,
            cache_root=cache_root,
            store_clouds=True,
        )
        report["empirical"] = empirical_summary

        plot_error_distribution_comparison(
            synth_errors=synthetic_val_result.errors_df,
            empirical_errors=empirical_result.errors_df,
            out_path=output_root / "plots" / "recon_error_compare_synth_empirical.png",
        )

        plot_latent_pca_comparison(
            synth_embeddings_df=synthetic_val_result.embeddings_df,
            empirical_embeddings_df=empirical_result.embeddings_df,
            out_path=output_root / "plots" / "latent_pca_synth_vs_empirical.png",
        )

        plot_latent_pca_comparison_by_group(
            synth_embeddings_df=synthetic_val_result.embeddings_df,
            empirical_embeddings_df=empirical_result.embeddings_df,
            out_path=output_root / "plots" / "latent_pca_synth_vs_empirical_by_group.png",
        )

        per_empirical, group_summary, proximity_stats, synth_nn_dist = compute_empirical_synthetic_proximity(
            synth_embeddings_df=synthetic_val_result.embeddings_df,
            empirical_embeddings_df=empirical_result.embeddings_df,
        )
        per_empirical.to_csv(output_root / "empirical" / "proximity_to_synthetic.csv", index=False)
        group_summary.to_csv(output_root / "empirical" / "proximity_group_summary.csv", index=False)
        report["empirical_embedding_position"] = proximity_stats
        report["empirical_group_summary"] = group_summary.to_dict(orient="records")

        plot_nn_distance_comparison(
            synth_nn_dist=synth_nn_dist,
            empirical_nn_dist=per_empirical["nn_dist_to_synth"].to_numpy(dtype=float),
            out_path=output_root / "plots" / "nn_distance_synth_vs_empirical.png",
        )
        plot_empirical_group_proximity_boxplot(
            per_empirical_df=per_empirical,
            out_path=output_root / "plots" / "empirical_group_nn_boxplot.png",
        )

        if not args.disable_umap_3d:
            print("[eval] 3D UMAP preview (synthetic vs empirical)")
            umap_input = build_umap_preview_dataframe(
                synth_embeddings_df=synthetic_val_result.embeddings_df,
                empirical_embeddings_df=empirical_result.embeddings_df,
                max_synth=args.umap_max_synth,
                max_empirical=args.umap_max_empirical,
                seed=args.seed,
            )
            umap_points, umap_meta = compute_umap_3d_embeddings(
                embeddings_df=umap_input,
                random_state=args.umap_random_state,
                n_neighbors=args.umap_n_neighbors,
                min_dist=args.umap_min_dist,
                metric=args.umap_metric,
            )
            umap_points.to_csv(output_root / "empirical" / "umap3d_points.csv", index=False)
            plot_umap_3d_preview(
                umap_df=umap_points,
                out_path=output_root / "plots" / "umap3d_synth_vs_empirical.png",
            )
            plot_umap_3d_empirical_only(
                umap_df=umap_points,
                out_path=output_root / "plots" / "umap3d_empirical_by_group.png",
            )

            umap_points_with_dist = umap_points.merge(
                per_empirical[
                    [
                        "artifact_path",
                        "nn_dist_to_synth",
                        "nn_dist_percentile_vs_synth",
                        "mahalanobis2_vs_synth",
                    ]
                ],
                on="artifact_path",
                how="left",
            )

            preview_stats = None
            preview_subdir = "umap3d_previews"
            if not args.disable_umap_click_preview:
                print("[eval] generating click previews for interactive UMAP")
                umap_points_with_dist, preview_stats = attach_umap_pointcloud_previews(
                    umap_df=umap_points_with_dist,
                    cloud_pairs_by_source={
                        "synthetic_val": synthetic_val_result.cloud_pairs,
                        "empirical": empirical_result.cloud_pairs,
                    },
                    previews_dir=output_root / "plots" / preview_subdir,
                    max_points=args.umap_preview_max_points,
                    image_size_px=args.umap_preview_size_px,
                    seed=args.seed,
                )

            umap_points_with_dist.to_csv(output_root / "empirical" / "umap3d_points_with_distance.csv", index=False)
            save_interactive_umap_3d_html(
                umap_df=umap_points_with_dist,
                out_path=output_root / "plots" / "umap3d_interactive_by_group.html",
                preview_subdir=preview_subdir,
            )
            save_interactive_umap_3d_distance_html(
                umap_df=umap_points_with_dist,
                out_path=output_root / "plots" / "umap3d_interactive_nn_distance.html",
                distance_col="nn_dist_to_synth",
                preview_subdir=preview_subdir,
            )
            report["empirical_umap3d"] = {
                **umap_meta,
                "num_points_used": int(umap_points.shape[0]),
                "num_synth_used": int((umap_points["source"] == "synthetic_val").sum()),
                "num_empirical_used": int((umap_points["source"] == "empirical").sum()),
                "interactive_group_html": str((output_root / "plots" / "umap3d_interactive_by_group.html").resolve()),
                "interactive_distance_html": str((output_root / "plots" / "umap3d_interactive_nn_distance.html").resolve()),
                "click_preview_enabled": bool(not args.disable_umap_click_preview),
                "click_preview_max_points": int(args.umap_preview_max_points),
                "click_preview_size_px": int(args.umap_preview_size_px),
            }
            if preview_stats is not None:
                report["empirical_umap3d"]["click_preview_stats"] = preview_stats

    print("[eval] interpolation diagnostics")
    if args.interp_source == "empirical":
        if empirical_result is None:
            raise ValueError("--interp-source empirical requires --empirical-dir")
        interp_source = empirical_result.embeddings_df
    else:
        interp_source = synthetic_val_result.embeddings_df

    if bool(args.interp_file_a) != bool(args.interp_file_b):
        raise ValueError("Provide both --interp-file-a and --interp-file-b, or neither.")

    if args.interp_file_a and args.interp_file_b:
        missing = [
            key
            for key in [args.interp_file_a, args.interp_file_b]
            if key not in set(interp_source["artifact_path"].tolist())
        ]
        if missing:
            raise ValueError(
                f"Interpolation artifacts not found in chosen source split: {missing}. "
                "Use paths exactly as listed in the split embeddings.csv artifact_path column."
            )

    report["interpolation"] = save_interpolation_artifacts(
        model=model,
        embeddings_df=interp_source,
        output_dir=output_root / "interpolation",
        device=device,
        steps=args.interp_steps,
        seed=args.seed,
        file_a=args.interp_file_a,
        file_b=args.interp_file_b,
        max_points_in_strip=args.vis_max_points,
    )

    save_json(output_root / "evaluation_report.json", report)
    write_markdown_summary(output_root / "EVALUATION_SUMMARY.md", report)

    print(f"[done] evaluation outputs written to: {output_root}")
    print(f"[done] summary report: {output_root / 'evaluation_report.json'}")
    print(f"[done] summary guide:  {output_root / 'EVALUATION_SUMMARY.md'}")


if __name__ == "__main__":
    main()
