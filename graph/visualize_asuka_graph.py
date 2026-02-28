from pathlib import Path

import japanize_matplotlib
import matplotlib.pyplot as plt
import networkx as nx

ROOT = Path('/home/user/yano/workspace/graph')
GRAPHML = ROOT / 'asuka_personal.graphml'
OUT_PNG = ROOT / 'asuka_personal_graph.png'
OUT_ID_PNG = ROOT / 'asuka_personal_graph_id.png'


def color_for_type(node_type: str) -> str:
    palette = {
        'person': '#1f77b4',
        'need': '#ff7f0e',
        'fear': '#d62728',
        'defense': '#9467bd',
        'drive': '#e377c2',
        'state': '#2ca02c',
        'identity': '#8c564b',
        'transition': '#17becf',
        'interpersonal_process': '#bcbd22',
        'stabilizer': '#7f7f7f',
        'symbolic_coping': '#aec7e8',
        'value_anchor': '#ffbb78',
        'recovery_state': '#98df8a',
    }
    return palette.get(node_type, '#cccccc')


def main() -> None:
    _ = japanize_matplotlib
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = [
        'IPAexGothic',
        'Noto Sans CJK JP',
        'TakaoGothic',
        'Yu Gothic',
        'DejaVu Sans',
    ]
    g = nx.read_graphml(GRAPHML)

    pos = nx.spring_layout(g, seed=42, k=1.2)

    node_colors = []
    labels = {}
    for node, attrs in g.nodes(data=True):
        node_type = attrs.get('node_type', '')
        node_colors.append(color_for_type(node_type))
        labels[node] = attrs.get('label', node)

    plt.figure(figsize=(22, 14), dpi=150)
    nx.draw_networkx_edges(
        g,
        pos,
        arrows=True,
        arrowstyle='-|>',
        arrowsize=14,
        width=1.0,
        alpha=0.45,
        edge_color='#777777',
    )
    nx.draw_networkx_nodes(
        g,
        pos,
        node_color=node_colors,
        node_size=1700,
        edgecolors='#222222',
        linewidths=0.7,
    )
    nx.draw_networkx_labels(
        g,
        pos,
        labels=labels,
        font_size=8,
        font_color='#111111',
    )

    plt.title('Asuka Personal/Psychological Graph', fontsize=14)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(OUT_PNG, bbox_inches='tight')
    print(f'Visualization written: {OUT_PNG}')

    id_labels = {node: node for node in g.nodes()}
    plt.figure(figsize=(22, 14), dpi=150)
    nx.draw_networkx_edges(
        g,
        pos,
        arrows=True,
        arrowstyle='-|>',
        arrowsize=14,
        width=1.0,
        alpha=0.45,
        edge_color='#777777',
    )
    nx.draw_networkx_nodes(
        g,
        pos,
        node_color=node_colors,
        node_size=1700,
        edgecolors='#222222',
        linewidths=0.7,
    )
    nx.draw_networkx_labels(
        g,
        pos,
        labels=id_labels,
        font_size=9,
        font_color='#111111',
    )
    plt.title('Asuka Personal/Psychological Graph (Node IDs)', fontsize=14)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(OUT_ID_PNG, bbox_inches='tight')
    print(f'Visualization written: {OUT_ID_PNG}')


if __name__ == '__main__':
    main()
