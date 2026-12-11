| Method | Top-1 | Top-3 | Hit@5 | MRR@10 | nDCG@5 |
|---|---|---|---|---|---|
| Keyword baseline (symptoms only) | 0.879 | 0.959 | 0.953 | 0.906 | 0.866 |
| Plain RAG (note-text embeddings) | 0.938 | 0.977 | 0.974 | 0.943 | 0.929 |
| Semantic only | 0.960 | 0.990 | 0.985 | 0.972 | 0.954 |
| Overlap only | 0.949 | 0.990 | 0.985 | 0.956 | 0.936 |
| Ours without temporal | 0.960 | 0.994 | 0.992 | 0.968 | 0.951 |
| Ours without semantic | 0.972 | 0.997 | 0.993 | 0.978 | 0.960 |
| Ours without overlap | 0.961 | 0.990 | 0.985 | 0.964 | 0.934 |
| Ours without demographics | 0.971 | 0.994 | 0.993 | 0.979 | 0.963 |
| Ours without outcome | 0.972 | 0.994 | 0.992 | 0.976 | 0.960 |
| Ours (full) | 0.967 | 0.993 | 0.993 | 0.978 | 0.963 |
| Ours (full), labs unavailable | 0.946 | 0.993 | 0.988 | 0.953 | 0.922 |
| History-known, labs unavailable: ours (full) | 0.993 | 0.996 | 0.993 | 0.988 | 0.977 |
| History-known, labs unavailable: without temporal | 0.943 | 0.996 | 0.993 | 0.947 | 0.920 |
| History-known, labs unavailable: keyword baseline | 0.882 | 0.971 | 0.964 | 0.902 | 0.860 |