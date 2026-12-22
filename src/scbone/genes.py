"""Explicit, order-preserving gene vocabulary IO (no identifier guessing)."""

from pathlib import Path


def read_gene_vocabulary(path, *, has_header=False):
    lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    # The supplied paper vocabulary has an explicit gene_name/index schema.
    # Validate its numeric order instead of treating the header as an extra gene.
    indexed = bool(lines and lines[0].split("\t") == ["gene_name", "index"])
    if has_header or indexed:
        lines = lines[1:]
    if indexed:
        for i, line in enumerate(lines):
            fields = line.split("\t")
            if len(fields) != 2 or fields[1] != str(i):
                raise ValueError(
                    "Indexed vocabulary rows must follow consecutive zero-based indices"
                )
    genes = [line.split("\t")[0].strip() for line in lines]
    if not genes or any(not g for g in genes) or len(set(genes)) != len(genes):
        raise ValueError("Vocabulary must contain unique, nonempty gene IDs, one per row")
    return tuple(genes)
