#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

(WVC 2025) Graph-based nearest centroid for image classification

Created 16/05/2025

Alexandre L. M. Levada

"""

# Imports
import sys
import time
import warnings
import networkx as nx
import sklearn.datasets as skdata
import matplotlib.pyplot as plt
import numpy as np
import sklearn.neighbors as sknn
import sklearn.utils.graph as sksp
import scipy.sparse._csr
from numpy import dot
from numpy import trace
from numpy.linalg import inv
from sklearn import preprocessing
from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.neighbors import NearestCentroid
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.manifold import Isomap
from xgboost import XGBClassifier

# To avoid unnecessary warning messages
warnings.simplefilter(action='ignore')

# Train the GNCC classifier
def train_geo_NCC(treino, target_treino):
    m = treino.shape[1]
    c = len(np.unique(target_treino))    
    # Matrix to store the c centroids
    centros = np.zeros((c, m))
    # Compute the centroids
    for i in range(c):
        indices = np.where(target_treino==i)[0]
        amostras = treino[indices, :]
        centros[i, :] = amostras.mean(axis=0)
    return centros
    
def build_kNN_Graph(data, nn):
    # Build a graph
    CompleteGraph = sknn.kneighbors_graph(data, n_neighbors=n-1, mode='distance')
    # Adjacency matrix
    W_K = CompleteGraph.toarray()
    # NetworkX format
    K_n = nx.from_numpy_array(W_K)
    # MST
    W_mst = nx.minimum_spanning_tree(K_n)
    mst = [(u, v, d) for (u, v, d) in W_mst.edges(data=True)]
    mst_edges = []
    for edge in mst:
        edge_tuple = (edge[0], edge[1], edge[2]['weight'])
        mst_edges.append(edge_tuple)
    # Create the k-NNG
    knnGraph = sknn.kneighbors_graph(data, n_neighbors=nn, mode='distance')
    # Adjacency matrix
    W = knnGraph.toarray()
    # NetworkX format
    G = nx.from_numpy_array(W)
    # To assure the k-NNG is connected we add te MST edges
    G.add_weighted_edges_from(mst_edges)
    return G


# Test the GNCC classifier
def test_geo_NCC(teste, target_teste, nn, centros):
    n = teste.shape[0]
    k = centros.shape[0]
    m = teste.shape[1]
    # Labels for the test set samples
    rotulos = np.zeros(teste.shape[0]) 
    # Append the c centroids in the test data
    data = np.vstack((teste, centros))
    # Build a graph
    CompleteGraph = sknn.kneighbors_graph(data, n_neighbors=n-1, mode='distance')
    # Adjacency matrix
    W_K = CompleteGraph.toarray()
    # NetworkX format
    K_n = nx.from_numpy_array(W_K)
    # MST
    W_mst = nx.minimum_spanning_tree(K_n)
    mst = [(u, v, d) for (u, v, d) in W_mst.edges(data=True)]
    mst_edges = []
    for edge in mst:
        edge_tuple = (edge[0], edge[1], edge[2]['weight'])
        mst_edges.append(edge_tuple)
    # Create the k-NNG
    knnGraph = sknn.kneighbors_graph(data, n_neighbors=nn, mode='distance')
    # Adjacency matrix
    W = knnGraph.toarray()
    # NetworkX format
    G = nx.from_numpy_array(W)
    # To assure the k-NNG is connected we add te MST edges
    G.add_weighted_edges_from(mst_edges)
    # Array for geodesic distances
    distancias = np.zeros((k, n+k))
    coord_centros = list(range(n, n+k))
    for j in range(k):
        # Dijkstra's algorithm for geodesic distances
        length, path = nx.single_source_dijkstra(G, coord_centros[j])
        # Sort vertices
        dists = list(dict(sorted(length.items())).values()) 
        distancias[j, :] = dists
    # Labels
    rotulos = np.zeros(n)    
    # Assign labels to data points
    for j in range(n):
        rotulos[j] = distancias[:, j].argmin()
    # Return labels
    return rotulos

# Plot the KNN graph
def plot_network(G, target, layout):
    color_map = []
    for i in range(len(G.nodes())):
        if target[i] == 0:
            color_map.append('blue')
        elif target[i] == 1:
            color_map.append('red')
        elif target[i] == 2:
            color_map.append('green')
        elif target[i] == 3:
            color_map.append('purple')
        elif target[i] == 4:
            color_map.append('orange')
        elif target[i] == 5:
            color_map.append('magenta')
        elif target[i] == 6:
            color_map.append('darkkhaki')
        elif target[i] == 7:
            color_map.append('brown')
        elif target[i] == 8:
            color_map.append('salmon')
        elif target[i] == 9:
            color_map.append('cyan')
        elif target[i] == 10:
            color_map.append('darkcyan')
        else:
            color_map.append('black')
    plt.figure(1)
    # Há vários layouts, mas spring é um dos mais bonitos
    if layout == 'spring':
        pos = nx.spring_layout(G, iterations=50)
    else:
        pos = nx.kamada_kawai_layout(G) # ideal para plotar a árvore!
    nx.draw_networkx(G, pos, node_size=20, node_color=color_map, with_labels=False, width=0.25, alpha=0.4)
    plt.show()


#%%%%%%%%%%%%%%%%%%%%  Data loading
# NCC x GNCC
X = skdata.load_digits()
#X = skdata.fetch_openml(name='mfeat-pixel', version=1)
#X = skdata.fetch_openml(name='optdigits', version=1)
#X = skdata.fetch_openml(name='satimage', version=1)
#X = skdata.fetch_openml(name='texture', version=1)

dados = X['data']
target = X['target']  

if 'details' in X.keys():    
    if X['details']['name'] == 'optdigits':
        dados, _, target, _ = train_test_split(dados, target, train_size=0.5, random_state=42)
    if X['details']['name'] == 'satimage':
        dados, _, target, _ = train_test_split(dados, target, train_size=0.5, random_state=42)
    if X['details']['name'] == 'texture':
        dados, _, target, _ = train_test_split(dados, target, train_size=0.5, random_state=42)

# To deal with sparse matrix data
if type(dados) == scipy.sparse._csr.csr_matrix:
    dados = dados.todense()
    dados = np.asarray(dados)
else:
    if not isinstance(dados, np.ndarray):
        cat_cols = dados.select_dtypes(['category']).columns
        dados[cat_cols] = dados[cat_cols].apply(lambda x: x.cat.codes)
        # Convert to numpy
        dados = dados.to_numpy()
        target = target.to_numpy()

# Remove nan's
dados = np.nan_to_num(dados)

n = dados.shape[0]
m = dados.shape[1]
c = len(np.unique(target))
#nn = round(np.sqrt(n))      # number of nearest neighbors
nn = round(np.log(n))      # number of nearest neighbors

# labels represented as int
rotulos = list(np.unique(target))
numbers = np.zeros(n)
for i in range(n):
    numbers[i] = rotulos.index(target[i])

print('N = ', n)
print('M = ', m)
print('C = %d' %c)
print('K = %d' %nn)
print()

sample_list = [0.1, 0.2, 0.3, 0.4, 0.5]
rep_list = list(range(30))

acc_ncc = []
acc_topncc = []
prec_ncc = []
prec_topncc = []
rec_ncc = []
rec_topncc = []
f1_ncc = []
f1_topncc = []

medias = np.zeros(5)
desvios = np.zeros(5)

medias_gncc = np.zeros(5)
desvios_gncc = np.zeros(5)

inicio = time.time()

for k, size in enumerate(sample_list):
    for i in rep_list:
        # Divide conjunto em treino e teste
        X_train, X_test, y_train, y_test = train_test_split(dados, numbers, train_size=size)

        # Apply regular NCC
        ncc = NearestCentroid()
        ncc.fit(X_train, y_train) 
        y_pred = ncc.predict(X_test)
        acc = balanced_accuracy_score(y_test, y_pred)
        acc_ncc.append(acc)
        prec = precision_score(y_test, y_pred, average='macro')
        rec = recall_score(y_test, y_pred, average='macro')
        f1 = f1_score(y_test, y_pred, average='macro')
        prec_ncc.append(prec)
        rec_ncc.append(rec)
        f1_ncc.append(f1)
        
        # Apply GNCC
        centros = train_geo_NCC(X_train, y_train)
        rotulos = test_geo_NCC(X_test, y_test, nn, centros)
        acc = balanced_accuracy_score(y_test, rotulos)
        prec = precision_score(y_test, rotulos, average='macro')
        rec = recall_score(y_test, rotulos, average='macro')
        f1 = f1_score(y_test, rotulos, average='macro')
        acc_topncc.append(acc)
        prec_topncc.append(prec)
        rec_topncc.append(rec)
        f1_topncc.append(f1)


    fim = time.time()
    print()
    print('Elapsed time: %f s' %(fim-inicio))
    print()

    m = sum(acc_ncc)/len(acc_ncc)
    d = np.std(np.array(acc_ncc))

    medias[k] = m
    desvios[k] = d

    print('Treino', size)
    print('Média ACC (NCC): ', m)
    print('Desvio padrão ACC (NCC): ', d)
    
    m = sum(acc_topncc)/len(acc_topncc)
    d = np.std(np.array(acc_topncc))

    medias_gncc[k] = m
    desvios_gncc[k] = d

    print('Média ACC (GEO-NCC): ', m)
    print('Desvio padrão ACC (GEO-NCC): ', d)
    print()

print('Mediana ACC (NCC): ', np.median(medias))
print('Mediana ACC (GEO-NCC): ', np.median(medias_gncc))


# Plot graphics
plt.figure(1)
plt.plot(sample_list, medias_gncc, color='blue', label='GEO-NCC')
plt.plot(sample_list, medias, color='red', label='NCC')
plt.legend()
plt.xlabel('Training set size')
plt.ylabel('Balanced Accuracies')
plt.savefig('Accuracies.png')
plt.show()
plt.close()

# Plot k-NN graph
G = build_kNN_Graph(dados, nn)
plot_network(G, numbers, 'kawai')