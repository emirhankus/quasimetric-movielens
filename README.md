# Extended Pseudo-Quasi-Metric Spaces for Asymmetric Recommendation

Reference implementation for Chapter 6 of the B.Sc. graduation thesis:

> **Computational Analysis of Order Theory and Topological Structures in Extended Pseudo-Quasi-Metric Spaces**  
> *(Genişletilmiş Pseudo-Quasi Metrik Uzaylarda Sıralama Teorisi ve Topolojik Yapıların Hesaplamalı Analizi)*  
> Emirhan Kuş — Department of Mathematics, Erciyes University (2026)  
> Supervisor: Assoc. Prof. Dr. Nazmiye Alemdar

---

## Motivation

Standard similarity and distance measures used in collaborative filtering—such as Cosine, Jaccard, or Euclidean distance—assume symmetry: $d(x, y) = d(y, x)$. In real user-item interaction logs, however, preference entailment is strongly directional. Users who enjoy a niche or auteur film $x$ frequently also like canonical classics $y$, whereas the reverse conditional probability $P(x \mid y)$ is substantially lower.

By dropping the symmetry axiom and allowing infinite distances, an **extended pseudo-quasi-metric space** $(X, d)$ encodes specialization order, $x \le_d y \iff d(x, y) = 0$ (Kopperman, 1988), asymmetric open-ball neighborhoods $B_d(x, \varepsilon)$, and an induced directed graph $G_d$ within a single mathematical structure.

---

## Method

Let $X = \lbrace x_1, \dots, x_n \rbrace$ be a finite item set and $T(x) \subseteq T_{\text{train}}$ denote the set of training users with a positive interaction (rating $\ge 4.0$) on item $x$.

### 1. Empirical Conditional Self-Information

$$
P(y \mid x) = \frac{\lvert T(x) \cap T(y) \rvert}{\lvert T(x) \rvert}, \qquad c(x, y) = \begin{cases}
-\ln P(y \mid x), & P(y \mid x) > 0, \\
\infty, & P(y \mid x) = 0.
\end{cases}
$$

### 2. Shortest-Path Closure (Floyd–Warshall)

Raw empirical costs $c(x, y)$ do not necessarily satisfy the triangle inequality (388 violating triples on the MovieLens training split). Taking the minimum path cost over all finite chains in $X$,

$$
d(x, y) = \min \left\lbrace \sum_{k=0}^{m-1} c(v_k, v_{k+1}) \;\middle\vert\; m \ge 1,\; v_0 = x,\; v_m = y \right\rbrace
$$

guarantees $d(x, x) = 0$ and $d(x, z) \le d(x, y) + d(y, z)$, yielding a valid extended pseudo-quasi-metric space $(X, d)$.

### 3. Open-Ball Recommendation & Induced Digraph

- Given a query item $x$, Top-*k* recommendation selects the $k$ nearest items inside the forward open ball $B_d(x, \varepsilon_k(x)) = \lbrace y \in X \setminus \lbrace x \rbrace : d(x, y) < \varepsilon_k(x) \rbrace$.
- Following Yıldız & Künzi (2022), $X \times X$ decomposes into disjoint sets $G_d \sqcup G_d^{-1} \sqcup Z$, where $G_d = \lbrace (x, y) : d(x, y) < d(y, x) \rbrace$ captures directional preference flow.

---

## Experimental Results

Experiments are conducted on **MovieLens (`ml-latest-small`)** (100,836 ratings; filtered to ratings $\ge 4.0$, top $\lvert X \rvert = 50$ movies, 442 users with $\ge 5$ liked items, 80% / 20% user-disjoint train/test split, 1,304 held-out test queries).

| Distance Measure | Space Type | HitRate@5 (%) | Precision@5 (%) | MRR@5 (%) |
| :--- | :--- | :---: | :---: | :---: |
| **Quasi-Metric $d(x, y)$** | **Asymmetric ($T_0$-Quasi-Metric)** | **96.17** | **59.71** | **79.56** |
| Cosine Distance | Symmetric | 91.87 | 55.49 | 73.42 |
| Jaccard Distance | Symmetric (Metric) | 91.18 | 54.40 | 72.89 |
| Symmetrization $d_s(x, y) = \max\lbrace d(x,y), d(y,x) \rbrace$ | Symmetric (Metric) | 91.03 | 51.38 | 70.14 |

Symmetrizing the exact same quasi-metric via $d_s(x, y) = \max\lbrace d(x, y), d(y, x) \rbrace$ drops `Precision@5` by **8.33 percentage points** and `MRR@5` by **9.42 percentage points**, isolating the predictive value of directional asymmetry.

### Figures

**1. Top-5 Recommendation Performance on Held-Out Test Users**
![Top-5 Benchmark](figures/fig3_top5_benchmark.png)

**2. Extended Pseudo-Quasi-Metric Matrix $d(x, y)$ (8-Movie Subspace)**
![Quasi-Metric Heatmap](figures/fig1_quasimetric_heatmap.png)

**3. Induced Directed Graph $G_d$ ($d(y, x) - d(x, y) > 0.45$)**
![Induced Directed Graph](figures/fig2_induced_digraph.png)

---

## Repository Structure

```text
.
├── quasimetric_movielens.py     # Data pipeline, Floyd-Warshall closure, topological checks & evaluation
├── figures/
│   ├── fig1_quasimetric_heatmap.png
│   ├── fig2_induced_digraph.png
│   └── fig3_top5_benchmark.png
├── results/
│   ├── asymmetric_pairs.csv     # Top directional pairs vs. symmetric baselines
│   └── benchmark_metrics.csv    # Held-out test set HitRate@5, Precision@5, MRR@5
├── requirements.txt
└── LICENSE
```

## Reproduction

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 quasimetric_movielens.py
```

The script automatically downloads and caches `ml-latest-small.zip` under `./data/` on first run.

---

## Türkçe Açıklama

Bu depo, Erciyes Üniversitesi Fen Fakültesi Matematik Bölümü'nde hazırlanan *"Genişletilmiş Pseudo-Quasi Metrik Uzaylarda Sıralama Teorisi ve Topolojik Yapıların Hesaplamalı Analizi"* başlıklı lisans bitirme tezinin 6. Bölüm deneysel analiz kodlarını içerir.

MovieLens (`ml-latest-small`) veri seti üzerinde ampirik koşullu olasılıklardan $c(x, y) = -\ln P(y \mid x)$ geçiş maliyetleri tanımlanmış ve Floyd–Warshall en kısa yol kapanışı uygulanarak üçgen eşitsizliğini sağlayan genişletilmiş pseudo-quasi metrik uzay $(X, d)$ inşa edilmiştir (elde edilen uzayın $T_0$ ayrılma aksiyomunu sağladığı da sayısal olarak doğrulanmıştır). Kullanıcı bazlı %80 eğitim / %20 test ayrımında ileri açık yuvar komşulukları $B_d(x, \varepsilon)$ üzerinden yapılan Top-5 öneri değerlendirmesinde önerilen asimetrik model (%96,17 HitRate@5, %79,56 MRR@5), simetrizasyon metriği $d_s$, Kosinüs mesafesi ve Jaccard mesafesini tüm ölçütlerde geride bırakmıştır.

---

## References

- Alexandrov, P. S. (1937). Diskrete Räume. *Matematicheskii Sbornik*, 2(44), 501–519.
- Kopperman, R. (1988). All topologies come from generalized metrics. *The American Mathematical Monthly*, 95(2), 89–97.
- Yıldız, F., & Künzi, H.-P. A. (2022). A directed graph associated with a $T_0$-quasi-metric space. *Transactions on Combinatorics*, 11(3), 237–254.
- Harper, F. M., & Konstan, J. A. (2015). The MovieLens datasets: History and context. *ACM Transactions on Interactive Intelligent Systems*, 5(4), 1–19.
