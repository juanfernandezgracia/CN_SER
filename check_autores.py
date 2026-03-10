import pandas as pd
import re
import unicodedata
from collections import defaultdict
from difflib import SequenceMatcher

CSV_PATH = "citation-network-clean-v1.csv"
SRC_COL = "autores"
DST_COL = "autores_citados_lista_new"

# Ajustes
MAX_BUCKET = 300          # evita buckets enormes (p.ej., apellidos tipo "wang")
SIM_THRESHOLD = 0.88      # similitud 0..1 (sube a 0.92 si salen demasiados falsos positivos)
MAX_PAIRS_PER_BUCKET = 2000  # limita comparaciones por bucket para no explotar

def normalize_name(s: str) -> str:
    """Normalización conservadora: baja ruido sin intentar 'adivinar' identidades."""
    s = str(s).strip().lower()
    # quitar acentos
    s = "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))
    # reemplazar puntuación por espacios
    s = re.sub(r"[^\w\s]", " ", s)
    # colapsar espacios
    s = re.sub(r"\s+", " ", s).strip()
    return s

def name_parts(norm: str):
    """Extrae apellido (última palabra) y primera palabra/inicial."""
    parts = norm.split()
    if not parts:
        return "", "", ""
    last = parts[-1]
    first = parts[0]
    first_initial = first[0] if first else ""
    return first, first_initial, last

def is_initial_first(first: str) -> bool:
    """Detecta si el nombre es solo una inicial (e.g., 'j')."""
    return len(first) == 1

def sim(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()

def main():
    df = pd.read_csv(CSV_PATH, usecols=[SRC_COL, DST_COL]).dropna(subset=[SRC_COL, DST_COL])

    # Recolectar todos los nombres (lado citante + citado)
    raw_names = []
    raw_names.extend(df[SRC_COL].astype(str).tolist())
    raw_names.extend(df[DST_COL].astype(str).tolist())

    raw_names = [n.strip() for n in raw_names if str(n).strip()]
    unique_raw = sorted(set(raw_names))
    print(f"Total menciones (src+dst): {len(raw_names):,}")
    print(f"Nombres únicos RAW:        {len(unique_raw):,}")

    # Normalización conservadora
    norm_map = defaultdict(set)  # norm -> {raw variants}
    for rn in unique_raw:
        nn = normalize_name(rn)
        if nn:
            norm_map[nn].add(rn)

    unique_norm = list(norm_map.keys())
    print(f"Nombres únicos NORMALIZADOS (sin acentos/puntos/case): {len(unique_norm):,}")

    # ¿Cuántos colapsan por normalización?
    multi = [(nn, sorted(list(vars))) for nn, vars in norm_map.items() if len(vars) > 1]
    multi_sorted = sorted(multi, key=lambda x: len(x[1]), reverse=True)

    print(f"\nNorms con >1 variante RAW: {len(multi_sorted):,}")
    if multi_sorted:
        print("Top 10 colapsos por normalización:")
        for nn, vars in multi_sorted[:10]:
            print(f"  [{len(vars)}] {nn}  <-  {vars[:5]}{' ...' if len(vars) > 5 else ''}")

    # Bloqueo por (apellido, inicial) para buscar candidatos tipo "j morgan" vs "joseph morgan"
    buckets = defaultdict(list)  # (last, first_initial) -> [norm_name]
    for nn in unique_norm:
        first, fi, last = name_parts(nn)
        if last and fi:
            buckets[(last, fi)].append(nn)

    # Generar candidatos: mismo apellido+inicial, una forma "inicial" y otra "nombre completo"
    candidates = []
    skipped_big = 0

    for (last, fi), names in buckets.items():
        if len(names) < 2:
            continue
        if len(names) > MAX_BUCKET:
            skipped_big += 1
            continue

        initials = []
        fulls = []
        for nn in names:
            first, _, _ = name_parts(nn)
            (initials if is_initial_first(first) else fulls).append(nn)

        if not initials or not fulls:
            continue

        # Comparar iniciales con fulls, con límite para no explotar
        pair_count = 0
        for a in initials:
            for b in fulls:
                pair_count += 1
                if pair_count > MAX_PAIRS_PER_BUCKET:
                    break
                # similitud sobre la string normalizada completa
                score = sim(a, b)
                if score >= SIM_THRESHOLD:
                    # guarda las variantes RAW representativas
                    a_raw = "; ".join(sorted(list(norm_map[a]))[:6])
                    b_raw = "; ".join(sorted(list(norm_map[b]))[:6])
                    candidates.append({
                        "last": last,
                        "first_initial": fi,
                        "norm_a": a,
                        "norm_b": b,
                        "similarity": round(score, 4),
                        "raw_variants_a": a_raw,
                        "raw_variants_b": b_raw,
                        "action": ""  # tú puedes poner: merge / keep / unsure
                    })
            if pair_count > MAX_PAIRS_PER_BUCKET:
                break

    cand_df = pd.DataFrame(candidates).sort_values(["last", "first_initial", "similarity"], ascending=[True, True, False])
    out_csv = "author_candidate_duplicates.csv"
    cand_df.to_csv(out_csv, index=False)

    print(f"\nBuckets procesados: {len(buckets):,}")
    print(f"Buckets omitidos por ser demasiado grandes (>{MAX_BUCKET}): {skipped_big:,}")
    print(f"Candidatos (posibles duplicados) guardados en: {out_csv}")
    print(f"Total candidatos: {len(cand_df):,}")

    if len(cand_df) > 0:
        print("\nEjemplos (top 15 por similitud):")
        for _, r in cand_df.sort_values("similarity", ascending=False).head(15).iterrows():
            print(f"- {r['similarity']:.4f}  {r['norm_a']}  <->  {r['norm_b']}")
            print(f"    a: {r['raw_variants_a']}")
            print(f"    b: {r['raw_variants_b']}")

    print("\nInterpretación rápida:")
    print("- 'Nombres únicos RAW' = lo que estás contando ahora (labels distintas).")
    print("- 'NORMALIZADOS' suele bajar un poco (quita tildes/puntos).")
    print("- El CSV de candidatos te muestra casos tipo inicial vs nombre completo para revisar.")
    print("  No hace merges automáticos porque habría falsos positivos (apellidos comunes).")

if __name__ == "__main__":
    main()

