# Phase 4 Retrieval Ablation Results

| Config | k | Tune P@k | Tune R@k | Tune MRR | Held-out P@k | Held-out R@k | Held-out MRR |
|---|---:|---:|---:|---:|---:|---:|---:|
| `vector_clean` | 3 | 0.733 | 0.875 | 0.833 | 0.556 | 0.815 | 0.704 |
| `vector_clean` | 5 | 0.680 | 0.925 | 0.833 | 0.422 | 0.907 | 0.732 |
| `vector_clean` | 8 | 0.531 | 0.925 | 0.833 | 0.292 | 0.963 | 0.732 |
| `bm25_clean` | 3 | 0.567 | 0.775 | 0.767 | 0.370 | 0.722 | 0.648 |
| `bm25_clean` | 5 | 0.580 | 0.850 | 0.777 | 0.311 | 0.759 | 0.676 |
| `bm25_clean` | 8 | 0.481 | 0.975 | 0.790 | 0.250 | 0.852 | 0.676 |
| `hybrid_clean` | 3 | 0.700 | 0.850 | 0.800 | 0.444 | 0.833 | 0.685 |
| `hybrid_clean` | 5 | 0.680 | 1.000 | 0.812 | 0.400 | 0.963 | 0.713 |
| `hybrid_clean` | 8 | 0.569 | 1.000 | 0.812 | 0.347 | 1.000 | 0.713 |
| `vector_raw_with_boilerplate` | 3 | 0.683 | 0.725 | 0.750 | 0.407 | 0.556 | 0.556 |
| `vector_raw_with_boilerplate` | 5 | 0.650 | 0.725 | 0.750 | 0.333 | 0.556 | 0.556 |
| `vector_raw_with_boilerplate` | 8 | 0.631 | 0.725 | 0.750 | 0.292 | 0.556 | 0.556 |
| `hybrid_raw_with_boilerplate` | 3 | 0.633 | 0.725 | 0.725 | 0.407 | 0.556 | 0.556 |
| `hybrid_raw_with_boilerplate` | 5 | 0.630 | 0.725 | 0.725 | 0.333 | 0.556 | 0.556 |
| `hybrid_raw_with_boilerplate` | 8 | 0.606 | 0.750 | 0.725 | 0.292 | 0.556 | 0.556 |
