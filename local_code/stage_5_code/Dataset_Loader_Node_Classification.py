'''
Concrete IO class for a specific dataset
'''

# Copyright (c) 2017 Jiawei Zhang <jwzhanggy@gmail.com>
# License: TBD

#imports
#(changed "code.base_class" to "local_code.base_class" so it matches our folder names)
from local_code.base_class.dataset import dataset
import torch
import numpy as np
import scipy.sparse as sp


#loads one graph dataset (cora, citeseer or pubmed) from its node file and link file
#and returns the node features, labels, normalized adjacency matrix and the train/test node indices
class Dataset_Loader(dataset):
    data = None
    dataset_name = None
    dataset_source_folder_path = None   #folder with the node and link files, e.g. '../../data/stage_5_data/cora'
    seed = 2                            #random seed for picking the train/test nodes
    normalize_features = True           #row-normalize the node features (see feature_normalize below)

    #train/test sizes from the ReadMe: 20 training nodes per class for every dataset,
    #150 testing nodes per class for cora and 200 per class for citeseer and pubmed
    train_per_class = 20
    test_per_class = {'cora': 150, 'citeseer': 200, 'pubmed': 200}

    def __init__(self, seed=None, dName=None, dDescription=None):
        super(Dataset_Loader, self).__init__(dName, dDescription)
        if seed is not None:
            self.seed = seed

    def adj_normalize(self, mx):
        """normalize sparse matrix"""
        #this does D^-1/2 * A * D^-1/2 (the normalization from the GCN paper)
        rowsum = np.array(mx.sum(1))
        r_inv = np.power(rowsum, -0.5).flatten()
        r_inv[np.isinf(r_inv)] = 0.
        r_mat_inv = sp.diags(r_inv)
        mx = r_mat_inv.dot(mx).dot(r_mat_inv)
        return mx

    def sparse_mx_to_torch_sparse_tensor(self, sparse_mx):
        """Convert a sparse matrix to a torch sparse tensor."""
        sparse_mx = sparse_mx.tocoo().astype(np.float32)
        indices = torch.from_numpy(np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
        values = torch.from_numpy(sparse_mx.data)
        shape = torch.Size(sparse_mx.shape)
        #torch.sparse.FloatTensor is deprecated in newer pytorch versions so we use sparse_coo_tensor instead
        #(check_invariants=True just makes pytorch double check the matrix and stops a warning from printing)
        return torch.sparse_coo_tensor(indices, values, shape, check_invariants=True)

    def feature_normalize(self, mx):
        #row-normalizes the features so each node's feature values add up to 1
        #(the original GCN code does this too, it helps most on citeseer where some papers have way more words than others)
        rowsum = np.array(mx.sum(1))
        r_inv = np.power(rowsum, -1.0).flatten()
        r_inv[np.isinf(r_inv)] = 0.     #nodes with no features would divide by 0, so just leave them as 0
        r_mat_inv = sp.diags(r_inv)
        return r_mat_inv.dot(mx)

    def encode_onehot(self, labels):
        #sorted() so the class -> number mapping is the same every run
        #(with a plain set() the order can change between runs since python randomizes string hashing)
        classes = sorted(set(labels))
        classes_dict = {c: np.identity(len(classes))[i, :] for i, c in enumerate(classes)}
        onehot_labels = np.array(list(map(classes_dict.get, labels)), dtype=np.int32)
        return onehot_labels, classes

    def sample_train_test(self, labels):
        #randomly picks train_per_class training nodes and test_per_class testing nodes from each class
        #train and test nodes never overlap
        rng = np.random.RandomState(self.seed)
        num_test = self.test_per_class[self.dataset_name]
        idx_train, idx_test = [], []
        for c in range(labels.max() + 1):
            #all the nodes in this class, shuffled
            class_nodes = np.where(labels == c)[0]
            rng.shuffle(class_nodes)
            idx_train.extend(class_nodes[:self.train_per_class])
            idx_test.extend(class_nodes[self.train_per_class:self.train_per_class + num_test])
        return sorted(idx_train), sorted(idx_test)

    def load(self):
        """Load citation network dataset"""
        print('Loading {} dataset...'.format(self.dataset_name))

        # load node data from file
        idx_features_labels = np.genfromtxt("{}/node".format(self.dataset_source_folder_path), dtype=np.dtype(str))
        features = sp.csr_matrix(idx_features_labels[:, 1:-1], dtype=np.float32)
        onehot_labels, classes = self.encode_onehot(idx_features_labels[:, -1])

        # load link data from file and build graph
        idx = np.array(idx_features_labels[:, 0], dtype=np.int32)
        idx_map = {j: i for i, j in enumerate(idx)}
        reverse_idx_map = {i: j for i, j in enumerate(idx)}
        edges_unordered = np.genfromtxt("{}/link".format(self.dataset_source_folder_path), dtype=np.int32)
        edges = np.array(list(map(idx_map.get, edges_unordered.flatten())), dtype=np.int32).reshape(edges_unordered.shape)
        adj = sp.coo_matrix((np.ones(edges.shape[0]), (edges[:, 0], edges[:, 1])), shape=(onehot_labels.shape[0], onehot_labels.shape[0]), dtype=np.float32)
        #make the graph undirected (the links are directed in the files but GCN uses a symmetric adjacency matrix)
        adj = adj + adj.T.multiply(adj.T > adj) - adj.multiply(adj.T > adj)
        #add self loops (A + I) so each node also keeps its own features, then normalize
        norm_adj = self.adj_normalize(adj + sp.eye(adj.shape[0]))

        # convert to pytorch tensors
        if self.normalize_features:
            features = self.feature_normalize(features)
        features = torch.FloatTensor(np.array(features.todense()))
        labels = torch.LongTensor(np.where(onehot_labels)[1])
        adj = self.sparse_mx_to_torch_sparse_tensor(norm_adj)

        #the template just had example index ranges here, so we replaced them with
        #the random per-class sampling the ReadMe asks for
        idx_train, idx_test = self.sample_train_test(labels.numpy())

        idx_train = torch.LongTensor(idx_train)
        idx_test = torch.LongTensor(idx_test)
        print('nodes:', features.shape[0], '| features:', features.shape[1], '| links:', edges.shape[0],
              '| classes:', len(classes))
        print('train nodes:', len(idx_train), '| test nodes:', len(idx_test))

        train_test = {'idx_train': idx_train, 'idx_test': idx_test}
        graph = {'node': idx_map, 'edge': edges, 'X': features, 'y': labels, 'classes': classes,
                 'utility': {'A': adj, 'reverse_idx': reverse_idx_map}}
        return {'graph': graph, 'train_test': train_test}
