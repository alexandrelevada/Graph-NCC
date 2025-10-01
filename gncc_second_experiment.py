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


#%%%%%%%%%%%%%%%%%%%%  Data loading
# GNCC x KNN x SVM x XGBoost
#X = skdata.fetch_openml(name='Olivetti_Faces', version=1)
#X = skdata.fetch_openml(name='Satellite', version=1)
X = skdata.fetch_openml(name='one-hundred-plants-margin', version=1)

dados = X['data']
target = X['target']  

if 'details' in X.keys():    
    if X['details']['name'] == 'Satellite':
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

# Convert labels to int
rotulos = list(np.unique(target))
numbers = np.zeros(n)
for i in range(n):
    numbers[i] = rotulos.index(target[i])

print('N = ', n)
print('M = ', m)
print('C = %d' %c)
print('K = %d' %nn)
print()

sample_list = [0.6]
rep_list = list(range(30))

acc_svm = []
acc_knn = []
acc_topncc = []
acc_xgb = []
prec_svm = []
prec_knn = []
prec_topncc = []
prec_xgb = []
rec_svm = []
rec_knn = []
rec_topncc = []
rec_xgb = []
f1_svm = []
f1_knn = []
f1_topncc = []
f1_xgb = []

medias_gncc = np.zeros(5)
desvios_gncc = np.zeros(5)

medias_knn = np.zeros(5)
desvios_knn = np.zeros(5)

medias_svm = np.zeros(5)
desvios_svm = np.zeros(5)

medias_xgb = np.zeros(5)
desvios_xgb = np.zeros(5)

inicio = time.time()

for k, size in enumerate(sample_list):
    for i in rep_list:
        # Divide conjunto em treino e teste
        X_train, X_test, y_train, y_test = train_test_split(dados, numbers, train_size=size)

        # Apply SVM
        svm = SVC(gamma='auto', kernel='rbf')
        svm.fit(X_train, y_train) 
        y_pred = svm.predict(X_test)    
        acc = balanced_accuracy_score(y_test, y_pred)
        acc_svm.append(acc)
        prec = precision_score(y_test, y_pred, average='macro')
        rec = recall_score(y_test, y_pred, average='macro')
        f1 = f1_score(y_test, y_pred, average='macro')
        prec_svm.append(prec)
        rec_svm.append(rec)
        f1_svm.append(f1)
        
        # Apply k-NN
        knn = KNeighborsClassifier(n_neighbors=5)
        knn.fit(X_train, y_train) 
        y_pred = knn.predict(X_test)
        acc = balanced_accuracy_score(y_test, y_pred)
        acc_knn.append(acc)
        prec = precision_score(y_test, y_pred, average='macro')
        rec = recall_score(y_test, y_pred, average='macro')
        f1 = f1_score(y_test, y_pred, average='macro')
        prec_knn.append(prec)
        rec_knn.append(rec)
        f1_knn.append(f1)
        
        # Apply XGBoost
        bst = XGBClassifier(n_estimators=30, max_depth=3, learning_rate=0.25)
        bst.fit(X_train, y_train)
        y_pred = bst.predict(X_test)
        acc = balanced_accuracy_score(y_test, y_pred)
        acc_xgb.append(acc)
        prec = precision_score(y_test, y_pred, average='macro')
        rec = recall_score(y_test, y_pred, average='macro')
        f1 = f1_score(y_test, y_pred, average='macro')
        prec_xgb.append(prec)
        rec_xgb.append(rec)
        f1_xgb.append(f1)
            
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
        
    m = sum(acc_topncc)/len(acc_topncc)
    d = np.std(np.array(acc_topncc))

    medias_gncc[k] = m
    desvios_gncc[k] = d

    print('Média ACC (GEO-NCC): ', m)
    print('Desvio padrão ACC (GEO-NCC): ', d)
    print()
    
    m = sum(acc_svm)/len(acc_svm)
    d = np.std(np.array(acc_svm))

    medias_svm[k] = m
    desvios_svm[k] = d

    print('Média ACC (SVM): ', m)
    print('Desvio padrão ACC (SVM): ', d)
    print()
    
    m = sum(acc_knn)/len(acc_knn)
    d = np.std(np.array(acc_knn))

    medias_knn[k] = m
    desvios_knn[k] = d

    print('Média ACC (k-NN): ', m)
    print('Desvio padrão ACC (k-NN): ', d)
    print()

    m = sum(acc_xgb)/len(acc_xgb)
    d = np.std(np.array(acc_xgb))

    medias_xgb[k] = m
    desvios_xgb[k] = d

    print('Média ACC (XGB): ', m)
    print('Desvio padrão ACC (XGB): ', d)
    print()