"""Asymmetric recommendation via extended pseudo-quasi-metrics on MovieLens.

Companion implementation for Chapter 6 of the B.Sc. thesis:
"Computational Analysis of Order Theory and Topological Structures in
Extended Pseudo-Quasi-Metric Spaces" (Erciyes University, Dept. of Mathematics).
Author: Emirhan Kus
"""

from __future__ import annotations

from pathlib import Path
import ssl
import urllib.request
import zipfile

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns

MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"

SHORT_TITLES = {
    "The Shawshank Redemption": "Shawshank Redemption",
    "Eternal Sunshine of the Spotless Mind": "Eternal Sunshine",
    "One Flew Over the Cuckoo's Nest": "One Flew Cuckoo's Nest",
    "Monty Python and the Holy Grail": "Monty Python Holy Grail",
    "The Lord of the Rings: The Fellowship of the Ring": "LOTR: Fellowship",
    "The Lord of the Rings: The Two Towers": "LOTR: Two Towers",
    "The Lord of the Rings: The Return of the King": "LOTR: Return of King",
    "Star Wars: Episode IV - A New Hope": "Star Wars: Ep. IV",
    "Star Wars: Episode V - The Empire Strikes Back": "Star Wars: Ep. V",
    "Star Wars: Episode VI - Return of the Jedi": "Star Wars: Ep. VI",
    "Raiders of the Lost Ark": "Raiders of Lost Ark",
    "The Silence of the Lambs": "Silence of the Lambs",
}


def load_movielens(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load MovieLens ml-latest-small from disk, downloading once if absent."""
    data_dir.mkdir(parents=True, exist_ok=True)
    archive = data_dir / "ml-latest-small.zip"
    if not archive.exists():
        print(f"Downloading {MOVIELENS_URL} ...")
        ctx = ssl._create_unverified_context()
        with urllib.request.urlopen(MOVIELENS_URL, context=ctx) as resp:
            archive.write_bytes(resp.read())

    with zipfile.ZipFile(archive, "r") as zf:
        ratings = pd.read_csv(zf.open("ml-latest-small/ratings.csv"))
        movies = pd.read_csv(zf.open("ml-latest-small/movies.csv"))
    return ratings, movies


def format_title(raw_title: str) -> str:
    """Strip release year and normalize article placement for plot readability."""
    title = raw_title.split(" (")[0].strip()
    if title.endswith(", The"):
        title = "The " + title[:-5]
    if title in SHORT_TITLES:
        return SHORT_TITLES[title]
    return title if len(title) <= 23 else title[:21].rstrip() + ".."


def wrap_label(text: str, width: int = 12) -> str:
    """Break node labels across lines so text stays inside circular nodes."""
    lines, current = [], ""
    for word in text.split():
        if not current:
            current = word
        elif len(current) + 1 + len(word) <= width:
            current += " " + word
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return "\n".join(lines)


def prepare_split(
    ratings: pd.DataFrame,
    movies: pd.DataFrame,
    n_items: int = 50,
    min_rating: float = 4.0,
    min_user_likes: int = 5,
    train_ratio: float = 0.80,
    seed: int = 42,
) -> dict:
    """Filter positive interactions and build a user-disjoint train/test split.

    Veri sızıntısını önlemek için kullanıcı bazlı %80 eğitim / %20 test ayrımı kurar.
    """
    liked = ratings[ratings["rating"] >= min_rating].copy()
    top_ids = liked["movieId"].value_counts().head(n_items).index.tolist()
    liked = liked[liked["movieId"].isin(top_ids)]

    user_counts = liked["userId"].value_counts()
    valid_users = user_counts[user_counts >= min_user_likes].index.tolist()
    liked = liked[liked["userId"].isin(valid_users)]

    title_lookup = dict(zip(movies["movieId"], movies["title"]))
    item_names = [format_title(title_lookup[mid]) for mid in top_ids]
    item_to_idx = {mid: idx for idx, mid in enumerate(top_ids)}

    np.random.seed(seed)
    users = np.array(valid_users)
    np.random.shuffle(users)

    cut = int(len(users) * train_ratio)
    train_users = set(users[:cut])
    test_users = set(users[cut:])

    train_df = liked[liked["userId"].isin(train_users)]
    test_df = liked[liked["userId"].isin(test_users)]

    train_user_list = list(train_users)
    user_to_row = {u: r for r, u in enumerate(train_user_list)}
    m_train = np.zeros((len(train_user_list), n_items), dtype=float)
    for row in train_df.itertuples():
        m_train[user_to_row[row.userId], item_to_idx[row.movieId]] = 1.0

    return {
        "m_train": m_train,
        "test_df": test_df,
        "item_names": item_names,
        "item_to_idx": item_to_idx,
        "n_train_users": len(train_users),
        "n_test_users": len(test_users),
        "n_interactions": len(liked),
    }


def count_triangle_violations(mat: np.ndarray, tol: float = 1e-12) -> int:
    """Count ordered triples (i, j, k) where mat[i, k] > mat[i, j] + mat[j, k]."""
    n = mat.shape[0]
    violations = 0
    for i in range(n):
        for j in range(n):
            for k in range(n):
                if mat[i, k] > mat[i, j] + mat[j, k] + tol:
                    violations += 1
    return violations


def build_distance_matrices(m_train: np.ndarray) -> dict[str, np.ndarray | int]:
    """Construct the extended pseudo-quasi-metric d(x,y) and symmetric baselines.

    c(x, y) = -ln P(y | x) ham maliyeti üzerinde Floyd-Warshall en kısa yol kapanışı
    uygulanarak üçgen eşitsizliğini sağlayan d(x, y) matrisi üretilir (Önerme 6.2.1).
    """
    n = m_train.shape[1]
    counts = m_train.sum(axis=0)        # |T(x)|
    co_occur = m_train.T @ m_train      # |T(x) \cap T(y)|

    cond_prob = co_occur / np.where(counts[:, None] > 0, counts[:, None], 1.0)
    with np.errstate(divide="ignore"):
        raw_cost = np.where(cond_prob > 0, -np.log(cond_prob), np.inf)
    np.fill_diagonal(raw_cost, 0.0)

    raw_violations = count_triangle_violations(raw_cost)

    # Shortest-path closure (Floyd-Warshall)
    quasi_d = raw_cost.copy()
    for k in range(n):
        quasi_d = np.minimum(quasi_d, quasi_d[:, k : k + 1] + quasi_d[k : k + 1, :])

    updated_pairs = int(np.sum(np.abs(raw_cost - quasi_d) > 1e-12))
    closed_violations = count_triangle_violations(quasi_d)

    # Conjugate d^{-1}(x,y) = d(y,x) and max-symmetrization d_s(x,y)
    sym_d = np.maximum(quasi_d, quasi_d.T)

    # Cosine distance: 1 - |T(x) \cap T(y)| / sqrt(|T(x)| * |T(y)|)
    norms = np.sqrt(counts)
    denom = np.outer(norms, norms)
    cos_dist = 1.0 - (co_occur / np.where(denom > 0, denom, 1.0))
    np.fill_diagonal(cos_dist, 0.0)

    # Jaccard distance: 1 - |T(x) \cap T(y)| / |T(x) \cup T(y)|
    union = counts[:, None] + counts[None, :] - co_occur
    jacc_dist = 1.0 - (co_occur / np.where(union > 0, union, 1.0))
    np.fill_diagonal(jacc_dist, 0.0)

    return {
        "quasi": quasi_d,
        "sym": sym_d,
        "cosine": cos_dist,
        "jaccard": jacc_dist,
        "raw_violations": raw_violations,
        "closed_violations": closed_violations,
        "updated_pairs": updated_pairs,
    }


def analyze_topology_and_digraph(quasi_d: np.ndarray, item_names: list[str]) -> None:
    """Verify T_0 separation, R_0 violation via open balls, and G_d partition."""
    n = quasi_d.shape[0]
    conj_d = quasi_d.T
    off_diag = ~np.eye(n, dtype=bool)
    tol = 1e-12

    t0_violations = int(np.sum((quasi_d == 0.0) & (conj_d == 0.0) & off_diag))
    g_d = (quasi_d + tol) < conj_d
    g_inv = (conj_d + tol) < quasi_d
    z_sym = np.abs(quasi_d - conj_d) <= tol

    print("Topological & Digraph Diagnostics (Yildiz & Kunzi, 2022):")
    print(f"  T_0 separation satisfied : {t0_violations == 0} (violations: {t0_violations})")
    print(
        f"  Partition of X x X ({n * n}): "
        f"|G_d| = {int(g_d.sum())}, |G_d^-1| = {int(g_inv.sum())}, "
        f"|Z| = {int(z_sym.sum())} (off-diagonal symmetric: {int((z_sym & off_diag).sum())})"
    )

    anchor = "Good Will Hunting"
    if anchor in item_names:
        idx = item_names.index(anchor)
        eps = 0.45
        fwd_ball = [
            f"{item_names[j]} ({quasi_d[idx, j]:.2f})"
            for j in np.argsort(quasi_d[idx])
            if j != idx and quasi_d[idx, j] < eps
        ]
        bwd_ball = [
            f"{item_names[j]} ({quasi_d[j, idx]:.2f})"
            for j in np.argsort(quasi_d[:, idx])
            if j != idx and quasi_d[j, idx] < eps
        ]
        print(f"  Forward open ball B_d('{anchor}', {eps})  : {', '.join(fwd_ball)}")
        print(
            f"  Conjugate ball B_d^-1('{anchor}', {eps}): "
            f"{', '.join(bwd_ball) if bwd_ball else 'singleton (self only) -> violates R_0'}\n"
        )


def extract_asymmetric_pairs(
    quasi_d: np.ndarray,
    sym_d: np.ndarray,
    cos_dist: np.ndarray,
    jacc_dist: np.ndarray,
    item_names: list[str],
) -> pd.DataFrame:
    """Rank directed item pairs (x -> y) by directional gap d(y,x) - d(x,y)."""
    n = quasi_d.shape[0]
    rows = []
    for i in range(n):
        for j in range(n):
            if i != j and quasi_d[i, j] < quasi_d[j, i]:
                rows.append(
                    {
                        "Pair (x -> y)": f"{item_names[i]} -> {item_names[j]}",
                        "d(x, y)": quasi_d[i, j],
                        "d(y, x)": quasi_d[j, i],
                        "|Delta d|": quasi_d[j, i] - quasi_d[i, j],
                        "d_s(x, y)": sym_d[i, j],
                        "Cosine": cos_dist[i, j],
                        "Jaccard": jacc_dist[i, j],
                    }
                )
    return pd.DataFrame(rows).sort_values("|Delta d|", ascending=False)


def evaluate_top_k(
    models: dict[str, np.ndarray],
    test_df: pd.DataFrame,
    item_to_idx: dict[int, int],
    k: int = 5,
) -> tuple[pd.DataFrame, int]:
    """Evaluate k-nearest open-ball recommendations B_d(x, eps_k) on held-out users."""
    user_histories = test_df.groupby("userId")["movieId"].apply(
        lambda s: [item_to_idx[m] for m in s]
    )

    summary = {}
    n_queries = 0
    for name, dist_mat in models.items():
        hits, precs, mrrs = [], [], []
        for items in user_histories:
            for x in items:
                targets = set(items) - {x}
                scores = dist_mat[x].copy()
                scores[x] = np.inf
                ranked = np.argsort(scores)[:k]
                rel = [1 if cand in targets else 0 for cand in ranked]

                hits.append(1.0 if sum(rel) > 0 else 0.0)
                precs.append(sum(rel) / float(k))

                rr = 0.0
                for rank_idx, is_hit in enumerate(rel, start=1):
                    if is_hit:
                        rr = 1.0 / rank_idx
                        break
                mrrs.append(rr)

        n_queries = len(hits)
        summary[name] = {
            f"HitRate@{k} (%)": np.mean(hits) * 100.0,
            f"Precision@{k} (%)": np.mean(precs) * 100.0,
            f"MRR@{k} (%)": np.mean(mrrs) * 100.0,
        }

    return pd.DataFrame(summary).T, n_queries


def save_figures(
    quasi_d: np.ndarray,
    item_names: list[str],
    benchmark_df: pd.DataFrame,
    fig_dir: Path,
) -> None:
    """Render 300 DPI figures for the heatmap, induced digraph G_d, and benchmark."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
    plt.rcParams["axes.unicode_minus"] = False

    # 8-movie subspace exhibiting the largest directional asymmetry
    top8 = np.argsort(np.max(np.abs(quasi_d - quasi_d.T), axis=1))[-8:][::-1]
    sub_names = [item_names[i] for i in top8]
    sub_df = pd.DataFrame(
        quasi_d[np.ix_(top8, top8)], index=sub_names, columns=sub_names
    )

    # Figure 1: Asymmetric quasi-metric heatmap
    fig, ax = plt.subplots(figsize=(9.2, 7.4))
    sns.heatmap(
        sub_df,
        annot=True,
        fmt=".2f",
        cmap="YlGnBu",
        linewidths=0.6,
        annot_kws={"size": 9.5},
        cbar_kws={"label": "Extended Pseudo-Quasi-Metric Distance $d(x, y)$"},
        ax=ax,
    )
    ax.set_title(
        "MovieLens Subspace: Extended Pseudo-Quasi-Metric Matrix $d(x, y)$",
        fontsize=12,
        fontweight="bold",
        pad=14,
    )
    ax.set_xlabel("Target Movie ($y$)", fontsize=10.5, labelpad=8)
    ax.set_ylabel("Source Movie ($x$)", fontsize=10.5, labelpad=8)
    plt.xticks(rotation=32, ha="right", fontsize=9.5)
    plt.yticks(rotation=0, fontsize=9.5)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig1_quasimetric_heatmap.png", dpi=300)
    plt.close(fig)

    # Figure 2: Induced directed graph G_d (dominant arcs with d(y,x) - d(x,y) > 0.45)
    digraph = nx.DiGraph()
    for nm in sub_names:
        digraph.add_node(nm)

    for a in range(len(top8)):
        for b in range(len(top8)):
            i, j = top8[a], top8[b]
            if i != j and quasi_d[i, j] < quasi_d[j, i] and (quasi_d[j, i] - quasi_d[i, j] > 0.45):
                digraph.add_edge(sub_names[a], sub_names[b], weight=quasi_d[i, j])

    hubs = [nm for nm in sub_names if digraph.in_degree(nm) >= 3]
    sources = [nm for nm in sub_names if nm not in hubs]
    ordered = hubs + sources
    angles = np.linspace(-0.22 * np.pi, 1.78 * np.pi, len(ordered), endpoint=False)
    pos = {
        nm: np.array([1.15 * np.cos(ang), 1.0 * np.sin(ang)])
        for nm, ang in zip(ordered, angles)
    }

    fig, ax = plt.subplots(figsize=(11.2, 8.4))
    colors = ["#1B4F72" if nm in hubs else "#2E6B9E" for nm in digraph.nodes()]
    nx.draw_networkx_nodes(
        digraph,
        pos,
        node_size=5200,
        node_color=colors,
        edgecolors="#0E2F44",
        linewidths=1.8,
        alpha=0.97,
        ax=ax,
    )
    nx.draw_networkx_labels(
        digraph,
        pos,
        labels={nm: wrap_label(nm, width=12) for nm in digraph.nodes()},
        font_size=8.3,
        font_color="white",
        font_weight="bold",
        ax=ax,
    )

    rad = 0.14
    nx.draw_networkx_edges(
        digraph,
        pos,
        arrowstyle="-|>",
        arrowsize=20,
        edge_color="#D35400",
        width=2.0,
        connectionstyle=f"arc3,rad={rad}",
        min_source_margin=38,
        min_target_margin=40,
        ax=ax,
    )

    for idx_e, (u, v, data) in enumerate(digraph.edges(data=True)):
        p1, p2 = pos[u], pos[v]
        chord = p2 - p1
        ctrl = 0.5 * (p1 + p2) + rad * np.array([chord[1], -chord[0]])
        t = 0.36 if (idx_e % 2 == 0) else 0.62
        pt = ((1 - t) ** 2) * p1 + 2 * (1 - t) * t * ctrl + (t**2) * p2
        ax.text(
            pt[0],
            pt[1],
            f"{data['weight']:.2f}",
            fontsize=8,
            fontweight="bold",
            color="#7E2F00",
            ha="center",
            va="center",
            bbox=dict(
                boxstyle="round,pad=0.22",
                facecolor="white",
                edgecolor="#E67E22",
                linewidth=0.9,
                alpha=0.94,
            ),
        )

    ax.set_title(
        "Induced Directed Graph $G_d$ on MovieLens Subspace\n"
        r"(Dominant asymmetric arcs: $d(y,x) - d(x,y) > 0.45$, edge labels show $d(x,y)$)",
        fontsize=11.5,
        fontweight="bold",
        pad=14,
    )
    ax.margins(0.18)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(fig_dir / "fig2_induced_digraph.png", dpi=300)
    plt.close(fig)

    # Figure 3: Test-set recommendation benchmark
    fig, ax = plt.subplots(figsize=(9.6, 5.8))
    plot_df = benchmark_df.copy()
    plot_df.index = [
        "Quasi-Metric $d(x,y)$\n(Proposed Asymmetric)",
        "Symmetrization $d_s(x,y)$\n($\\max\\{d(x,y), d(y,x)\\}$)",
        "Cosine Distance\n(Symmetric)",
        "Jaccard Distance\n(Symmetric)",
    ]
    plot_df.columns = ["HitRate@5", "Precision@5", "MRR@5"]

    plot_df.plot(
        kind="bar",
        ax=ax,
        color=["#1B4F72", "#2E86C1", "#E67E22"],
        width=0.72,
        edgecolor="white",
        linewidth=0.8,
    )
    ax.set_title(
        "Held-Out Test Set Recommendation Performance (Top-5)",
        fontsize=11.5,
        fontweight="bold",
        pad=14,
    )
    ax.set_ylabel("Score (%)", fontsize=10.5)
    ax.set_ylim(0, 116)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.set_axisbelow(True)
    plt.xticks(rotation=0, fontsize=9.2)
    plt.yticks(fontsize=9.5)
    ax.legend(
        title="Evaluation Metric",
        loc="upper center",
        ncol=3,
        frameon=True,
        fontsize=9.2,
        title_fontsize=9.5,
    )
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%", padding=3, fontsize=8.5, fontweight="bold")

    plt.tight_layout()
    plt.savefig(fig_dir / "fig3_top5_benchmark.png", dpi=300)
    plt.close(fig)


def main() -> None:
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 1000)

    base_dir = Path(__file__).resolve().parent
    ratings, movies = load_movielens(base_dir / "data")
    split = prepare_split(ratings, movies)

    print(
        f"Dataset: MovieLens ml-latest-small | |X| = { len(split['item_names']) } movies | "
        f"Users = {split['n_train_users'] + split['n_test_users']} "
        f"(train: {split['n_train_users']}, test: {split['n_test_users']}) | "
        f"Interactions = {split['n_interactions']:,}\n"
    )

    mats = build_distance_matrices(split["m_train"])
    print(
        f"Shortest-Path Closure (Floyd-Warshall):\n"
        f"  Raw cost C triangle violations : {mats['raw_violations']}\n"
        f"  Updated directed pairs         : {mats['updated_pairs']}\n"
        f"  Closed d(x,y) violations       : {mats['closed_violations']}\n"
    )

    analyze_topology_and_digraph(mats["quasi"], split["item_names"])

    pairs_df = extract_asymmetric_pairs(
        mats["quasi"],
        mats["sym"],
        mats["cosine"],
        mats["jaccard"],
        split["item_names"],
    )
    print("Top Asymmetric Movie Pairs:")
    print(pairs_df.head(8).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print()

    models = {
        "Quasi-Metric d(x,y)": mats["quasi"],
        "Symmetrization d_s(x,y)": mats["sym"],
        "Cosine Distance": mats["cosine"],
        "Jaccard Distance": mats["jaccard"],
    }
    bench_df, n_queries = evaluate_top_k(
        models, split["test_df"], split["item_to_idx"], k=5
    )
    print(f"Top-5 Evaluation on Held-Out Users ({split['n_test_users']} users, {n_queries} queries):")
    print(bench_df.round(2).to_string())
    print()

    results_dir = base_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    pairs_df.head(15).round(3).to_csv(results_dir / "asymmetric_pairs.csv", index=False)
    bench_df.round(2).to_csv(results_dir / "benchmark_metrics.csv")

    save_figures(mats["quasi"], split["item_names"], bench_df, base_dir / "figures")
    print("Saved figures to ./figures/ and CSV tables to ./results/.")


if __name__ == "__main__":
    main()
