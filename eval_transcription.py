import os
import base64
from PIL import Image
import io
import re
import json
import csv
from tqdm import tqdm
import pickle
import networkx as nx
from multiset import Multiset
import numpy as np
import ollama

os.system('ollama pull qwen3-vl')

#### Parameters #####

n_stemmata = 100 # Number of generated stemmata
min_size = 3  # minimum size of generated stemmata
max_size = 30
path = "transcription_data" # directory where figures along with ground truth metadata are stored
figure_dpi = 50 # resolution of generated pictures
results_fname = 'test1_result' # file where experiment results are stored

prompt_text='''
Task: Extract the hierarchical structure of the provided tree graph into a JSON adjacency list.

Extraction Rules:

    OCR Focus: Identify all node labels (Latin and Greek letters).

    Structure: Identify the parent-child relationships based on connecting lines.

    Format: Root nodes must be included. Leaf nodes should have an empty list [] or be omitted based on standard adjacency rules.

    Constraint: Output only valid JSON. No markdown headers or conversational filler.

Output Schema:
{"parent_label_1": ["child_label_1", "child_label_2",...], "parent_label_2" : [...], ...}
'''

##### 1) Generate Data ######

latin_letters = [
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M',
    'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
    'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm',
    'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z'
]

greek_letters = [
    'Γ', 'Δ', 'Θ', 'Λ', 'Ξ', 'Π', 'Σ', 'Φ', 'Ψ', 'Ω', "α",
    'β', 'γ', 'δ', 'ε', 'ζ', 'η', 'θ', 'ι', 'κ', 'λ', 'μ',
    'ν', 'ξ', 'π', 'ρ', 'ς', 'σ', 'τ', 'υ', 'φ', 'χ', 'ψ', 'ω'
]

all_letters = latin_letters + greek_letters

def random_digraph_uniform(n):
    unused_labels = set(latin_letters)
    G = nx.DiGraph()
    node = np.random.choice(list(unused_labels))
    G.add_node(node)
    unused_labels.remove(node)
    for k in range(1, n):
        root = np.random.choice(list(G.nodes()))
        node = np.random.choice(list(unused_labels))
        unused_labels.remove(node)
        G.add_node(node)
        G.add_edge(root, node)
    nx.set_node_attributes(G, {k:f'{k}' for k in G.nodes()}, 'label')
    nx.set_node_attributes(G, {k:'15' for k in G.nodes()}, 'fontsize')
    nx.set_node_attributes(G, {k:'none' for k in G.nodes()}, 'shape')
    nx.set_edge_attributes(G, {e:'none' for e in G.edges()}, 'arrowhead')
    return G

def main():

    # 1) data generation

    # Create artificial random trees pictures in *path* with 
    # corresponding well formated adjacency JSON lists in 
    # <path>/metadata.jsonl
    
    os.makedirs(path, exist_ok=True)

    l_metadata = []
    for k in tqdm(range(0,n_stemmata)):
        t= random_digraph_uniform(np.random.randint(3,30))
        nx.nx_pydot.write_dot(t, 'graph.dot')
        os.system(f'dot -Tpng -Gdpi={figure_dpi} graph.dot > {path}/st{k}.png')
        item = {"file_name" : f"st{k}.png", 
                "ground_truth" : json.dumps(nx.to_dict_of_lists(t))}
        l_metadata.append(item)

    with open(f'{path}/metadata.jsonl', 'w') as f:
        for x in l_metadata:
            print(json.dumps(x), file=f)
    
    # 2) transcription with Qwe3-vl

    # Transcribe trees with vlm used through ollama_python.
    # Final JSON file is obtained by parsing first matching {...}
    # Results of transcriptions along with ground truth and figure name are stored in 
    # results/<results_fname>

    responses = {}

    for k in tqdm(range(n_stemmata)):
        img_path = f'{path}/st{k}.png'
        with Image.open(img_path) as img:
            data = io.BytesIO()
            img.save(data, format='png')
            img_b64 = base64.b64encode(data.getvalue()).decode("utf-8")
            
        response = ollama.chat(
            model="qwen3-vl",
            messages=[
                {"role": "user",
                "content" : prompt_text,
                "images" : [img_b64]
                }
            ]
        )
        
        responses[k] = response

    ### process model responses

    with open(f'{path}/metadata.jsonl', 'r') as f:
        gt_text = f.readlines()


    experiment_results = []
    for k,line in enumerate(gt_text):
        dd = json.loads(line)
        adjacency_gt = json.loads(dd['ground_truth'])

        response_model = responses[k]
        response_parsed = re.findall(r'({[\S\s]*})', response["message"]["content"])[0]
        adjacency_model = json.loads(response_parsed)
        
        experiment_results.append({
            "file" : f"st{k}.png",
            "ground_truth" : adjacency_gt,
            "model_result" : adjacency_model
        })

    try:
        os.mkdir('results')
    except Exception as e:
        print(f'{e}')

    keys = ['file', 'ground_truth', 'model_result']

    os.makedirs("results", exist_ok=True)

    #with open(f'results/{results_fname}.csv', 'w', newline='') as output_file:
    #    dict_writer = csv.DictWriter(output_file, keys)
    #    dict_writer.writeheader()
    #    dict_writer.writerows(experiment_results)
    
    with open(f'results/{results_fname}.pkl', 'wb') as f:
        pickle.dump(experiment_results, f)

    # 3) model evaluation


    with open(f'results/{results_fname}.pkl', 'rb') as f:
        experiment_results = pickle.load(f)

    node_precision = {}
    node_recall = {}
    edge_precision = {}
    edge_recall = {}

    correct_edge_nb = {}
    correct_node_nb = {}
    node_nb_mr = {}
    node_nb_gt = {}
    edge_nb_mr = {}
    edge_nb_gt = {}

    for k,tree in enumerate(experiment_results):
        g1 = nx.from_dict_of_lists(tree['ground_truth'])
        g2 = nx.from_dict_of_lists(tree['model_result'])
        
        nodes_gt = Multiset(list(g1.nodes()))
        nodes_mr = Multiset(list(g2.nodes()))

        edges_gt = set([frozenset(e) for e in g1.edges()])
        edges_mr = set([frozenset(e) for e in g2.edges()])

        correct_nodes = set([n for n in nodes_mr if n in nodes_gt])
        correct_edges = set([e for e in edges_mr if e in edges_gt])

        correct_edge_nb[k] = len(correct_edges)
        correct_node_nb[k] = len(correct_nodes)

        node_precision[k] = len(correct_nodes) / len(nodes_mr)
        node_recall[k] = len(correct_nodes) / len(nodes_gt)

        edge_precision[k] = len(correct_edges) / len(edges_mr)
        edge_recall[k] = len(correct_edges) / len(edges_gt)

        node_nb_mr[k] = len(nodes_mr)
        node_nb_gt[k] = len(nodes_gt)
        edge_nb_mr[k] = len(edges_mr)
        edge_nb_gt[k] = len(edges_gt)

    mean_node_precision = sum(correct_node_nb.values()) / sum(node_nb_mr.values())
    mean_node_recall = sum(correct_node_nb.values()) / sum(node_nb_gt.values())
    mean_edge_precision = sum(correct_edge_nb.values()) / sum(edge_nb_mr.values())
    mean_edge_recall = sum(correct_edge_nb.values()) / sum(edge_nb_gt.values())

    print(f'''Mean node precision = {mean_node_precision}
    Mean node recall = {mean_node_recall}
    Mean edge precision = {mean_edge_precision}
    Mean edge recall = {mean_edge_recall}''')


if __name__ == '__main__':
    main()
