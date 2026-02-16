import numpy as np
import pandas as pd

from morphospace_vae.evaluation import (
    attach_umap_pointcloud_previews,
    build_umap_preview_dataframe,
    choose_farthest_pair,
    compute_umap_3d_embeddings,
    compute_empirical_synthetic_proximity,
    infer_empirical_group,
    merge_embeddings_with_params,
    normalize_key,
    save_interactive_umap_3d_distance_html,
    save_interactive_umap_3d_html,
    select_reconstruction_examples,
)


def test_normalize_key_supports_paths_and_ids() -> None:
    assert normalize_key("data/synth/123.stl") == "123"
    assert normalize_key("123.stl") == "123"
    assert normalize_key(123) == "123"


def test_infer_empirical_group_uses_first_folder() -> None:
    assert infer_empirical_group("aes_task/a1.stl") == "aes_task"
    assert infer_empirical_group("avg_task/subdir/a2.stl") == "avg_task"
    assert infer_empirical_group("single.stl") == "ungrouped"


def test_select_reconstruction_examples_returns_mixed_set() -> None:
    df = pd.DataFrame(
        {
            "artifact_path": [f"a{i}.stl" for i in range(10)],
            "chamfer": np.linspace(0.1, 1.0, 10),
        }
    )
    selected = select_reconstruction_examples(df, num_best=2, num_worst=2, num_random=2, seed=7)

    assert "a0.stl" in selected
    assert "a1.stl" in selected
    assert "a8.stl" in selected
    assert "a9.stl" in selected
    assert len(selected) >= 4


def test_merge_embeddings_with_params_matches_by_stem() -> None:
    emb = pd.DataFrame(
        {
            "artifact_path": ["001.stl", "002.stl", "x/003.stl"],
            "z0": [0.1, 0.2, 0.3],
            "z1": [0.4, 0.5, 0.6],
        }
    )
    params = pd.DataFrame(
        {
            "artifact_id": ["001", "003", "999"],
            "p1": [10.0, 30.0, 99.0],
        }
    )

    merged = merge_embeddings_with_params(
        embeddings_df=emb,
        params_df=params,
        embedding_key_col="artifact_path",
        params_key_col="artifact_id",
    )

    assert merged.shape[0] == 2
    assert set(merged["artifact_path"].tolist()) == {"001.stl", "x/003.stl"}


def test_choose_farthest_pair_returns_distinct_indices() -> None:
    emb = pd.DataFrame(
        {
            "artifact_path": ["a.stl", "b.stl", "c.stl"],
            "z0": [0.0, 1.0, 3.0],
            "z1": [0.0, 1.0, 3.0],
        }
    )

    i, j = choose_farthest_pair(emb, seed=0)
    assert i != j
    assert {i, j} == {0, 2}


def test_compute_empirical_synthetic_proximity_outputs_expected_fields() -> None:
    synth = pd.DataFrame(
        {
            "artifact_path": ["s0.stl", "s1.stl", "s2.stl", "s3.stl"],
            "z0": [0.0, 1.0, 2.0, 3.0],
            "z1": [0.0, 1.0, 2.0, 3.0],
        }
    )
    empirical = pd.DataFrame(
        {
            "artifact_path": ["aes_task/e0.stl", "avg_task/e1.stl"],
            "z0": [0.1, 2.9],
            "z1": [0.1, 2.9],
        }
    )

    per_empirical, group_summary, stats, synth_nn = compute_empirical_synthetic_proximity(
        synth_embeddings_df=synth,
        empirical_embeddings_df=empirical,
    )

    assert per_empirical.shape[0] == 2
    assert "nn_dist_to_synth" in per_empirical.columns
    assert "mahalanobis2_vs_synth" in per_empirical.columns
    assert set(group_summary["empirical_group"].tolist()) == {"aes_task", "avg_task"}
    assert "empirical_frac_above_nn_q95" in stats
    assert synth_nn.shape[0] == 4


def test_build_umap_preview_dataframe_subsets_and_marks_source() -> None:
    synth = pd.DataFrame(
        {
            "artifact_path": [f"s{i}.stl" for i in range(10)],
            "z0": np.linspace(0.0, 1.0, 10),
            "z1": np.linspace(1.0, 2.0, 10),
        }
    )
    emp = pd.DataFrame(
        {
            "artifact_path": [f"aes_task/e{i}.stl" for i in range(6)],
            "z0": np.linspace(0.2, 0.8, 6),
            "z1": np.linspace(1.2, 1.8, 6),
        }
    )

    out = build_umap_preview_dataframe(
        synth_embeddings_df=synth,
        empirical_embeddings_df=emp,
        max_synth=4,
        max_empirical=3,
        seed=1,
    )
    assert out.shape[0] == 7
    assert set(out["source"].tolist()) == {"synthetic_val", "empirical"}
    assert "empirical_group" in out.columns


def test_compute_umap_3d_embeddings_adds_coordinates() -> None:
    # Small but sufficient synthetic data for UMAP.
    n = 24
    df = pd.DataFrame(
        {
            "artifact_path": [f"x{i}.stl" for i in range(n)],
            "source": ["synthetic_val"] * n,
            "empirical_group": ["synthetic"] * n,
            "z0": np.linspace(0.0, 1.0, n),
            "z1": np.linspace(1.0, 2.0, n),
            "z2": np.linspace(-1.0, 0.5, n),
            "z3": np.linspace(0.2, 0.8, n),
        }
    )
    out, meta = compute_umap_3d_embeddings(
        embeddings_df=df,
        random_state=42,
        n_neighbors=10,
        min_dist=0.1,
        metric="euclidean",
    )
    assert out.shape[0] == n
    assert {"umap1", "umap2", "umap3"}.issubset(out.columns)
    assert meta["n_neighbors_used"] == 10


def test_save_interactive_umap_html_exports_files(tmp_path) -> None:
    df = pd.DataFrame(
        {
            "artifact_path": ["s0.stl", "s1.stl", "aes_task/e0.stl", "eng_task/e1.stl"],
            "source": ["synthetic_val", "synthetic_val", "empirical", "empirical"],
            "empirical_group": ["synthetic", "synthetic", "aes_task", "eng_task"],
            "umap1": [0.0, 1.0, 0.2, 0.8],
            "umap2": [0.0, 1.0, 0.1, 0.9],
            "umap3": [0.0, 1.0, 0.3, 0.7],
            "nn_dist_to_synth": [np.nan, np.nan, 0.12, 0.24],
        }
    )
    by_group = tmp_path / "group.html"
    by_dist = tmp_path / "dist.html"
    save_interactive_umap_3d_html(df, by_group)
    save_interactive_umap_3d_distance_html(df, by_dist)
    assert by_group.exists()
    assert by_dist.exists()
    assert "plotly" in by_group.read_text(encoding="utf-8").lower()


def test_attach_umap_pointcloud_previews_and_click_panel(tmp_path) -> None:
    n_pts = 128
    cloud = np.random.default_rng(0).normal(size=(n_pts, 3)).astype(np.float32)
    cloud_pairs = {
        "synthetic_val": {"s0.stl": (cloud, cloud)},
        "empirical": {"aes_task/e0.stl": (cloud, cloud)},
    }
    df = pd.DataFrame(
        {
            "artifact_path": ["s0.stl", "aes_task/e0.stl"],
            "source": ["synthetic_val", "empirical"],
            "empirical_group": ["synthetic", "aes_task"],
            "umap1": [0.0, 1.0],
            "umap2": [0.1, 0.9],
            "umap3": [0.2, 0.8],
            "nn_dist_to_synth": [np.nan, 0.2],
        }
    )

    with_previews, stats = attach_umap_pointcloud_previews(
        umap_df=df,
        cloud_pairs_by_source=cloud_pairs,
        previews_dir=tmp_path / "previews",
        max_points=64,
        image_size_px=128,
        seed=7,
    )

    assert "preview_image" in with_previews.columns
    assert stats["num_previews_generated"] == 2
    for name in with_previews["preview_image"].tolist():
        assert name
        assert (tmp_path / "previews" / name).exists()

    out_html = tmp_path / "interactive.html"
    save_interactive_umap_3d_html(
        with_previews,
        out_html,
        preview_subdir="previews",
    )
    text = out_html.read_text(encoding="utf-8")
    assert "plotly_click" in text
    assert "Selected Artifact" in text
