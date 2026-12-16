import json
from pathlib import Path


ROOT = Path(r"C:\Users\rafar\Documents\2026")
TESTS_DIR = ROOT / "PAGDoCalculusExplanation" / "tests"
OUT = TESTS_DIR / "test_pag_gci_step_by_step.ipynb"


def md_cell(text: str):
    return {"cell_type": "markdown", "metadata": {}, "source": text}


def code_cell(text: str):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text,
    }


cells = [
    md_cell(
        "# Step-by-step GCI on a PAG-style graph\n\n"
        "This notebook is a small, inspectable walkthrough of the current `CIDP -> evaluate_matrix -> GCI` pipeline.\n\n"
        "We use a simple confounded observational DAG represented as a `PAGMatrix` in `dag_mode=True`:\n\n"
        "- `Z -> X`\n"
        "- `Z -> Y`\n"
        "- `X -> Y`\n\n"
        "This gives us a nice example where the identified effect is not just a raw conditional `P(Y|X)`.\n"
    ),
    code_cell(
        "import math\n"
        "from itertools import product\n"
        "\n"
        "import matplotlib.pyplot as plt\n"
        "import networkx as nx\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "from IPython.display import Markdown, display\n"
        "\n"
        "from PAGDoCalculusExplanation.CIDP import cidp\n"
        "from PAGDoCalculusExplanation.PAGUtils import PAGMatrix, ARROW, TAIL, parents_of\n"
        "from PAGDoCalculusExplanation.do_explanation import do_explanation_node, plot_do_explanation\n"
        "from PAGDoCalculusExplanation.do_explanation_over_target_state import get_node_impact_over_state, plot_do_explanation_over_target_state\n"
        "from PAGDoCalculusExplanation.probUtils import evaluate, evaluate_matrix\n"
        "from PAGDoCalculusExplanation.utils import hellinger_matrix, max_hellinger\n"
    ),
    code_cell(
        "PARAMS = {\n"
        "    'n_samples': 1000,\n"
        "    'seed': 7,\n"
        "    'target_node': 'Y',\n"
        "    'intervention_node': 'X',\n"
        "    'target_state_for_erca': 'high',\n"
        "}\n"
        "PARAMS"
    ),
    code_cell(
        "def build_example_pag() -> PAGMatrix:\n"
        "    nodes = ['Z', 'X', 'Y']\n"
        "    amat = PAGMatrix(0, index=nodes, columns=nodes)\n"
        "    amat.attrs['dag_mode'] = True\n"
        "    amat.loc['Z', 'X'] = ARROW; amat.loc['X', 'Z'] = TAIL\n"
        "    amat.loc['Z', 'Y'] = ARROW; amat.loc['Y', 'Z'] = TAIL\n"
        "    amat.loc['X', 'Y'] = ARROW; amat.loc['Y', 'X'] = TAIL\n"
        "    return amat\n"
        "\n"
        "\n"
        "def sample_example_data(n=1000, seed=0) -> pd.DataFrame:\n"
        "    rng = np.random.default_rng(seed)\n"
        "    z_states = np.array(['low', 'mid', 'high'])\n"
        "    x_states = np.array(['low', 'mid', 'high'])\n"
        "    y_states = np.array(['low', 'mid', 'high'])\n"
        "\n"
        "    p_z = np.array([0.30, 0.45, 0.25])\n"
        "    p_x_given_z = {\n"
        "        'low':  np.array([0.70, 0.25, 0.05]),\n"
        "        'mid':  np.array([0.25, 0.50, 0.25]),\n"
        "        'high': np.array([0.05, 0.30, 0.65]),\n"
        "    }\n"
        "    p_y_given_xz = {\n"
        "        ('low', 'low'):   np.array([0.85, 0.12, 0.03]),\n"
        "        ('mid', 'low'):   np.array([0.65, 0.25, 0.10]),\n"
        "        ('high', 'low'):  np.array([0.40, 0.35, 0.25]),\n"
        "        ('low', 'mid'):   np.array([0.55, 0.30, 0.15]),\n"
        "        ('mid', 'mid'):   np.array([0.30, 0.45, 0.25]),\n"
        "        ('high', 'mid'):  np.array([0.12, 0.38, 0.50]),\n"
        "        ('low', 'high'):  np.array([0.25, 0.40, 0.35]),\n"
        "        ('mid', 'high'):  np.array([0.10, 0.30, 0.60]),\n"
        "        ('high', 'high'): np.array([0.04, 0.16, 0.80]),\n"
        "    }\n"
        "\n"
        "    z = rng.choice(z_states, size=n, p=p_z)\n"
        "    x = np.array([rng.choice(x_states, p=p_x_given_z[zi]) for zi in z], dtype=object)\n"
        "    y = np.array([rng.choice(y_states, p=p_y_given_xz[(xi, zi)]) for xi, zi in zip(x, z)], dtype=object)\n"
        "    return pd.DataFrame({'Z': z, 'X': x, 'Y': y})\n"
        "\n"
        "\n"
        "def draw_pag(amat: PAGMatrix):\n"
        "    G = nx.DiGraph()\n"
        "    G.add_nodes_from(amat.columns)\n"
        "    pos = {'Z': (0.0, 0.8), 'X': (1.0, 0.8), 'Y': (2.0, 0.0)}\n"
        "    fig, ax = plt.subplots(figsize=(5, 3.5))\n"
        "    nx.draw_networkx_nodes(G, pos, node_size=2400, node_color='#F4F1DE', node_shape='s', ax=ax)\n"
        "    nx.draw_networkx_labels(G, pos, font_size=14, font_weight='bold', ax=ax)\n"
        "    ax.annotate('', xy=pos['X'], xytext=pos['Z'], arrowprops=dict(arrowstyle='->', lw=2, color='#555555'))\n"
        "    ax.annotate('', xy=pos['Y'], xytext=pos['X'], arrowprops=dict(arrowstyle='->', lw=2, color='#555555'))\n"
        "    ax.annotate('', xy=pos['Y'], xytext=pos['Z'], arrowprops=dict(arrowstyle='->', lw=2, color='#555555'))\n"
        "    ax.set_title('Observed graph used in CIDP / GCI')\n"
        "    ax.axis('off')\n"
        "    plt.show()\n"
        "\n"
        "\n"
        "def qop_summary_ascii(Qop, query_key=None):\n"
        "    lines = [f'Qop has {len(Qop)} entries:']\n"
        "    for key, entry in Qop.items():\n"
        "        marker = '  <-- QUERY' if key == query_key else ''\n"
        "        key_str = str(sorted(set(key))) if key else 'obs'\n"
        "        if entry == 1:\n"
        "            lines.append(f'  {key_str}: 1{marker}')\n"
        "            continue\n"
        "        t = entry.get('type', '?')\n"
        "        p = entry.get('param', {})\n"
        "        if t == 'prop6':\n"
        "            dep = sorted(set(p.get('interv', []))) or 'obs'\n"
        "            lines.append(f'  {key_str}: prop6 -> depends on {dep}{marker}')\n"
        "        elif t == 'prop7':\n"
        "            d1 = sorted(set(p.get('num1', []))) or 'obs'\n"
        "            d2 = sorted(set(p.get('num2', []))) or 'obs'\n"
        "            dd = sorted(set(p.get('den', []))) or 'obs'\n"
        "            lines.append(f'  {key_str}: prop7 -> num1={d1}, num2={d2}, den={dd}{marker}')\n"
        "        elif t == 'sumset':\n"
        "            dep = p.get('interv')\n"
        "            dep_str = sorted(set(dep)) if dep else '?'\n"
        "            lines.append(f\"  {key_str}: sumset({sorted(p.get('sumset', []))}) -> {dep_str}{marker}\")\n"
        "        elif t == 'frac_cond':\n"
        "            dep = p.get('prob')\n"
        "            dep_str = sorted(set(dep)) if dep else '?'\n"
        "            lines.append(f\"  {key_str}: frac_cond / {sorted(p.get('den_sumset', []))} -> {dep_str}{marker}\")\n"
        "        elif t == 'none':\n"
        "            lines.append(f\"  {key_str}: P({sorted(p.get('var', []))}) under do({sorted(p.get('interv', []))}){marker}\")\n"
        "        else:\n"
        "            lines.append(f'  {key_str}: {t}{marker}')\n"
        "    return '\\n'.join(lines)\n"
        "\n"
        "\n"
        "def factorize_none_entry(amat: PAGMatrix, param: dict):\n"
        "    interv = set(param.get('interv', set()))\n"
        "    var = sorted(param.get('var', set()))\n"
        "    pieces = []\n"
        "    for v in var:\n"
        "        if v in interv:\n"
        "            continue\n"
        "        pa = [] if v in interv else [p for p in parents_of(amat, v) if p not in (interv - {v}) or p in interv]\n"
        "        if pa:\n"
        "            pieces.append((v, tuple(sorted(pa)), f\"P({v} | {', '.join(sorted(pa))})\"))\n"
        "        else:\n"
        "            pieces.append((v, tuple(), f\"P({v})\"))\n"
        "    return pieces\n"
        "\n"
        "\n"
        "def empirical_probability_table(data: pd.DataFrame, var: str, parents=None) -> pd.DataFrame:\n"
        "    parents = parents or []\n"
        "    if not parents:\n"
        "        tab = data[var].value_counts(normalize=True).rename('prob').reset_index()\n"
        "        tab.columns = [var, 'prob']\n"
        "        return tab.sort_values(var).reset_index(drop=True)\n"
        "    counts = data.groupby(parents + [var]).size().reset_index(name='count')\n"
        "    counts['prob'] = counts['count'] / counts.groupby(parents)['count'].transform('sum')\n"
        "    return counts.drop(columns=['count']).sort_values(parents + [var]).reset_index(drop=True)\n"
    ),
    code_cell(
        "amat = build_example_pag()\n"
        "data = sample_example_data(PARAMS['n_samples'], PARAMS['seed'])\n"
        "\n"
        "display(Markdown('## 1. Example PAGMatrix and sampled observational data'))\n"
        "display(amat)\n"
        "display(data.head())\n"
        "draw_pag(amat)\n"
    ),
    code_cell(
        "display(Markdown('## 2. Run CIDP for the GCI query $P_X(Y)$'))\n"
        "cidp_result = cidp(\n"
        "    amat,\n"
        "    x=PARAMS['intervention_node'],\n"
        "    y=PARAMS['target_node'],\n"
        "    verbose=False,\n"
        ")\n"
        "print('Identifiable?', cidp_result['id'])\n"
        "print('Query string :', cidp_result['query'])\n"
        "print('Query key    :', cidp_result['query_key'])\n"
        "print('\\nQexpr entries:')\n"
        "for key, expr in cidp_result['Qexpr'].items():\n"
        "    print(f'  {sorted(set(key))}: {expr}')\n"
        "print('\\nQop computation graph:')\n"
        "print(qop_summary_ascii(cidp_result['Qop'], cidp_result['query_key']))\n"
    ),
    code_cell(
        "display(Markdown('## 3. Manual reading of the simplification'))\n"
        "query_key = cidp_result['query_key']\n"
        "query_entry = cidp_result['Qop'][query_key]\n"
        "leaf_key = query_entry['param']['interv']\n"
        "leaf_entry = cidp_result['Qop'][leaf_key]\n"
        "pieces = factorize_none_entry(amat, leaf_entry['param'])\n"
        "\n"
        "print('Leaf entry used by the final sum:')\n"
        "print(leaf_entry)\n"
        "print('\\nFactorization used by the evaluator for the leaf term:')\n"
        "for _, _, piece in pieces:\n"
        "    print(' -', piece)\n"
        "\n"
        "sumset = sorted(query_entry['param']['sumset'])\n"
        "simplified_expr = ' * '.join(piece for _, _, piece in pieces)\n"
        "display(Markdown(\n"
        "    'For this graph, the identified query is interpreted numerically as:\\n\\n'\n"
        "    + f'$P_{{X}}(Y) = \\\\sum_{{{\", \".join(sumset)}}} {simplified_expr}$'\n"
        "))\n"
    ),
    code_cell(
        "display(Markdown('## 4. Probability tables that the evaluator needs'))\n"
        "for var, parents, piece in pieces:\n"
        "    display(Markdown(f'### {piece}'))\n"
        "    display(empirical_probability_table(data, var, list(parents)))\n"
    ),
    code_cell(
        "display(Markdown('## 5. Numerical evaluation of the identified expression'))\n"
        "evaluated = evaluate(\n"
        "    cidp_result,\n"
        "    data,\n"
        "    y=PARAMS['target_node'],\n"
        "    amat=amat,\n"
        ")\n"
        "display(evaluated)\n"
        "\n"
        "matrix = evaluate_matrix(\n"
        "    cidp_result,\n"
        "    data,\n"
        "    y=PARAMS['target_node'],\n"
        "    x=PARAMS['intervention_node'],\n"
        "    amat=amat,\n"
        ")\n"
        "display(Markdown('### Interventional matrix $P(Y \\mid do(X))$'))\n"
        "display(matrix)\n"
    ),
    code_cell(
        "display(Markdown('## 6. Final GCI result'))\n"
        "pairwise_h = hellinger_matrix(matrix)\n"
        "display(Markdown('### Pairwise Hellinger distances between do(X) columns'))\n"
        "display(pairwise_h)\n"
        "gci_value, xa, xb = max_hellinger(matrix)\n"
        "print(f'Max Hellinger distance: {gci_value:.6f}')\n"
        "print(f'Most different interventions: do(X={xa}) vs do(X={xb})')\n"
        "\n"
        "detail = do_explanation_node(\n"
        "    amat,\n"
        "    data,\n"
        "    PARAMS['intervention_node'],\n"
        "    PARAMS['target_node'],\n"
        "    return_details=True,\n"
        ")\n"
        "print('\\nDirect GCI helper output:')\n"
        "print(detail)\n"
    ),
    code_cell(
        "display(Markdown('## 7. Optional ERCA view on the same example'))\n"
        "erca_score, cluster, erca_details = get_node_impact_over_state(\n"
        "    amat,\n"
        "    data,\n"
        "    PARAMS['target_node'],\n"
        "    PARAMS['intervention_node'],\n"
        "    PARAMS['target_state_for_erca'],\n"
        "    return_details=True,\n"
        ")\n"
        "print('ERCA score:', erca_score)\n"
        "print('Best explanation cluster:', cluster)\n"
        "print('Details:', erca_details)\n"
    ),
    code_cell(
        "display(Markdown('## 8. Final graph plots'))\n"
        "fig_gci = plot_do_explanation(\n"
        "    amat,\n"
        "    data,\n"
        "    PARAMS['target_node'],\n"
        "    plot_edge_impact=True,\n"
        "    print_table=True,\n"
        "    print_table_only=False,\n"
        "    figsize=(9, 8),\n"
        ")\n"
        "plt.show(fig_gci)\n"
        "\n"
        "fig_erca = plot_do_explanation_over_target_state(\n"
        "    amat,\n"
        "    data,\n"
        "    PARAMS['target_node'],\n"
        "    PARAMS['target_state_for_erca'],\n"
        "    plot_edge_impact=True,\n"
        "    print_table=True,\n"
        "    figsize=(9, 8),\n"
        ")\n"
        "plt.show(fig_erca)\n"
    ),
]


nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.11",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}


OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print(OUT)
