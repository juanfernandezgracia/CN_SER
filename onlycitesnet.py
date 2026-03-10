import pandas as pd
import networkx as nx
from networkx.algorithms.community import greedy_modularity_communities

CSV_PATH = "citation-network-clean-v1.csv"
SRC_COL = "autores"
DST_COL = "autores_citados_lista_new"

# Ajustes (si tu PC es modesta, baja estos)
TOP_N = 20                 # cuántos mostrar en rankings
COMM_TOP_AUTHORS = 10      # autores "líderes" por comunidad
BRIDGE_K = 250             # muestreo para betweenness (más = más lento y más preciso)
MIN_COMM_SIZE = 30         # ignora comunidades muy pequeñas en el resumen

def build_graph(csv_path: str) -> nx.DiGraph:
    df = pd.read_csv(csv_path, usecols=[SRC_COL, DST_COL]).dropna(subset=[SRC_COL, DST_COL])
    G = nx.DiGraph()
    for _, r in df.iterrows():
        src = str(r[SRC_COL]).strip()
        dst = str(r[DST_COL]).strip()
        if src and dst:
            G.add_edge(src, dst)
    return G

def percentiles(values, ps=(0.50, 0.90, 0.95, 0.99)):
    values = sorted(values)
    if not values:
        return {}
    out = {}
    n = len(values)
    for p in ps:
        idx = int(p * (n - 1))
        out[p] = values[idx]
    out["max"] = values[-1]
    return out

def main():
    print("== Cargando y construyendo grafo de citas ==")
    G = build_graph(CSV_PATH)
    print(f"Nodos: {G.number_of_nodes():,}")
    print(f"Aristas: {G.number_of_edges():,}")

    # --- (3) Cola larga / clásicos muy citados ---
    print("\n== (3) Clasicos muy citados (in-degree) ==")
    in_deg = dict(G.in_degree())
    top_cited = sorted(in_deg.items(), key=lambda x: x[1], reverse=True)[:TOP_N]
    for a, n in top_cited:
        print(f"{n:5d}  {a}")

    pct = percentiles(list(in_deg.values()))
    print("\n== (3) Cola larga (percentiles de in-degree) ==")
    for k in [0.50, 0.90, 0.95, 0.99]:
        if k in pct:
            print(f"p{int(k*100):02d}: {pct[k]}")
    print(f"max: {pct.get('max', 0)}")

    # Convertimos a no-dirigido para comunidades + betweenness (más estándar)
    U = G.to_undirected()

    # Nos quedamos con el componente débil más grande para análisis estructural (suele tener más sentido)
    # (Si prefieres usar TODO el grafo, comenta este bloque.)
    print("\n== Preparando grafo para analisis estructural ==")
    largest_cc = max(nx.connected_components(U), key=len) if U.number_of_nodes() else set()
    U2 = U.subgraph(largest_cc).copy()
    print(f"Componente mas grande -> Nodos: {U2.number_of_nodes():,}  Aristas: {U2.number_of_edges():,}")

    # --- (1) Clusters densos / comunidades ---
    print("\n== (1) Comunidades (clusters densos) ==")
    # Greedy modularity es razonable sin dependencias extra; puede tardar, pero suele ser manejable.
    comms = list(greedy_modularity_communities(U2))
    sizes = sorted([len(c) for c in comms], reverse=True)
    print(f"Numero de comunidades: {len(comms)}")
    print("Tamaños top 10:", sizes[:10])

    # Para resumir comunidades: autores "centrales" por in-degree (en el grafo dirigido original) dentro de esa comunidad
    # Nota: U2 es subconjunto del componente grande; filtramos autores en esa comunidad.
    print(f"\nResumen de comunidades (solo las >= {MIN_COMM_SIZE} nodos):")
    # Ordenamos comunidades por tamaño
    comms_sorted = sorted(comms, key=len, reverse=True)
    shown = 0
    for idx, comm in enumerate(comms_sorted, start=1):
        if len(comm) < MIN_COMM_SIZE:
            continue
        shown += 1
        comm_list = list(comm)
        # ranking por in-degree en G (citas recibidas) dentro de la comunidad
        ranked = sorted(((n, in_deg.get(n, 0)) for n in comm_list), key=lambda x: x[1], reverse=True)[:COMM_TOP_AUTHORS]
        print(f"\nComunidad #{idx}  (tam={len(comm):,})  Top autores por citas recibidas:")
        for n, d in ranked:
            print(f"  {d:5d}  {n}")
        # no imprimir demasiadas
        if shown >= 10:
            print("\n(Paro tras 10 comunidades grandes; sube el limite si quieres.)")
            break

    # --- (2) Nodos puente / brokers ---
    print("\n== (2) Autores puente (betweenness centrality aprox) ==")
    # Aproximación para que no sea eterno: usa muestreo k
    k = min(BRIDGE_K, U2.number_of_nodes())
    btw = nx.betweenness_centrality(U2, k=k, seed=1, normalized=True)
    top_bridge = sorted(btw.items(), key=lambda x: x[1], reverse=True)[:TOP_N]
    for a, v in top_bridge:
        print(f"{v:.6f}  {a}")

    print("\nListo")

if __name__ == "__main__":
    main()

