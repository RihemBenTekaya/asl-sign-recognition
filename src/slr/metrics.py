"""Métriques de reconnaissance continue (séquences de mots)."""
from __future__ import annotations


def edit_operations(ref: list[str], hyp: list[str]) -> tuple[int, int, int]:
    """Nombre de (substitutions, suppressions, insertions) entre référence et hypothèse."""
    n, m = len(ref), len(hyp)
    # d[i][j] = (coût, S, D, I)
    d = [[(0, 0, 0, 0)] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        d[i][0] = (i, 0, i, 0)
    for j in range(1, m + 1):
        d[0][j] = (j, 0, 0, j)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                d[i][j] = d[i - 1][j - 1]
                continue
            c_sub, c_del, c_ins = d[i - 1][j - 1], d[i - 1][j], d[i][j - 1]
            best = min(
                (c_sub[0] + 1, c_sub[1] + 1, c_sub[2], c_sub[3]),
                (c_del[0] + 1, c_del[1], c_del[2] + 1, c_del[3]),
                (c_ins[0] + 1, c_ins[1], c_ins[2], c_ins[3] + 1),
            )
            d[i][j] = best
    _, s, dl, ins = d[n][m]
    return s, dl, ins


def word_error_rate(ref: list[str], hyp: list[str]) -> float:
    """WER = (S + D + I) / N. Peut dépasser 1 s'il y a beaucoup d'insertions."""
    s, d, i = edit_operations(ref, hyp)
    return (s + d + i) / max(len(ref), 1)
