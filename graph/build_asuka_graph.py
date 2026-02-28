import csv
from pathlib import Path

import networkx as nx

ROOT = Path('/home/user/yano/workspace/graph')
NODES_CSV = ROOT / 'asuka_personal_nodes.csv'
EDGES_CSV = ROOT / 'asuka_personal_edges.csv'
OUT_GRAPHML = ROOT / 'asuka_personal.graphml'


def build_graph() -> nx.DiGraph:
    g = nx.DiGraph()

    with NODES_CSV.open('r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            node_id = row['node_id']
            attrs = {k: v for k, v in row.items() if k != 'node_id'}
            g.add_node(node_id, **attrs)

    with EDGES_CSV.open('r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            src = row['source']
            dst = row['target']
            attrs = {k: v for k, v in row.items() if k not in ('source', 'target')}
            if 'weight' in attrs:
                try:
                    attrs['weight'] = float(attrs['weight'])
                except ValueError:
                    pass
            g.add_edge(src, dst, **attrs)

    return g


def main() -> None:
    g = build_graph()
    nx.write_graphml(g, OUT_GRAPHML)
    print(f'GraphML written: {OUT_GRAPHML}')
    print(f'nodes={g.number_of_nodes()} edges={g.number_of_edges()}')


if __name__ == '__main__':
    main()
