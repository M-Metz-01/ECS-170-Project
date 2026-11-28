'''
GCN model for node classification (cora, citeseer, pubmed)
'''

#imports
from local_code.base_class.method import method
from local_code.stage_5_code.Evaluate_Accuracy import Evaluate_Accuracy
import torch
from torch import nn
import numpy as np
import math


# one graph convolution layer: H_out = A_hat * H * W (+ bias)
# A_hat is the normalized adjacency matrix from the dataset loader, so each node's new
# features are a weighted average of its own features and its neighbors' features
class GraphConvolution(nn.Module):

    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        #weight matrix W (in_features x out_features)
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(out_features))
        else:
            self.bias = None
        self.reset_parameters()

    def reset_parameters(self):
        #random starting weights in [-1/sqrt(out), 1/sqrt(out)] (same as the original GCN code)
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, x, adj):
        #first multiply the features by the weights, then mix them over the graph with the sparse adjacency matrix
        support = torch.mm(x, self.weight)
        output = torch.sparse.mm(adj, support)
        if self.bias is not None:
            output = output + self.bias
        return output


# GCN model class; builds, trains, and predicts
# both course method and PyTorch model so the Setting class can call run() on it
class Method_GCN(method, nn.Module):
    data = None

    # default parameters (the scripts can override these)
    input_dim = 1433                      #num of features per node (cora has 1433)
    num_classes = 7                       #num of node classes (cora has 7)
    hidden_sizes = [16]                   #list of hidden GCN layer sizes (one 16 unit hidden layer like in the GCN paper)
    dropout = 0.5                         #dropout probability before each GCN layer
    max_epoch = 200                       #num of training epochs (each epoch = one pass over the whole graph)
    learning_rate = 0.01                  #adam learning rate
    weight_decay = 5e-4                   #L2 regularization, helps a lot since there are only 20 training nodes per class
    seed = 2                              #random seed
    history = None                        #loss/accuracy for each epoch, filled in during training

    def __init__(self, mName, mDescription, **kwargs):
        # creates the model: sets name, applies settings, and builds layers
        method.__init__(self, mName, mDescription)
        nn.Module.__init__(self)

        # overwrite default parameters with ones passed to it
        for k, v in kwargs.items():
            setattr(self, k, v)

        # set the seed before building so the starting weights are the same every run
        torch.manual_seed(self.seed)
        self._build()

    def _build(self):
        #builds the GCN layers: input -> hidden layer(s) -> output layer (one score per class)
        sizes = [self.input_dim] + self.hidden_sizes + [self.num_classes]
        self.gc_layers = nn.ModuleList()
        for i in range(len(sizes) - 1):
            self.gc_layers.append(GraphConvolution(sizes[i], sizes[i + 1]))

    def forward(self, x, adj):
        #sends all the node features through the GCN layers and returns a score for every class for every node
        h = x
        for i, layer in enumerate(self.gc_layers):
            h = nn.functional.dropout(h, self.dropout, training=self.training)
            h = layer(h, adj)
            #relu after every layer except the last one (the last one gives the raw class scores)
            if i < len(self.gc_layers) - 1:
                h = nn.functional.relu(h)
        return h

    def train(self, X, y, adj, idx_train, idx_test=None):
        #Trains model for max_epoch epochs and records results in history
        # note: nn.Module.train(mode) is overridden by the template's train(),
        # so we switch modes with nn.Module.train(self, ...) instead.
        # GCN is trained on the whole graph at once (no mini-batches): every node is sent through the network
        # since the neighbors are needed, but the loss only uses the labels of the training nodes

        #set random seed
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        optimizer = torch.optim.Adam(self.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        loss_function = nn.CrossEntropyLoss()
        #accuracy calculator
        accuracy_evaluator = Evaluate_Accuracy('training evaluator', '')

        #empty history lists, filled in once per epoch
        self.history = {'epoch': [], 'train_loss': [], 'train_acc': [], 'test_loss': [], 'test_acc': []}

        #loop through epochs
        for epoch in range(self.max_epoch):
            nn.Module.train(self, True)
            output = self.forward(X, adj)
            #loss is only computed on the training nodes
            train_loss = loss_function(output[idx_train], y[idx_train])
            optimizer.zero_grad()       #reset gradients
            train_loss.backward()       #compute the gradients
            optimizer.step()            #update weights

            #epoch-level monitoring (eval mode so dropout is off)
            nn.Module.train(self, False)
            with torch.no_grad():
                output = self.forward(X, adj)
                tr_loss = loss_function(output[idx_train], y[idx_train]).item()
                accuracy_evaluator.data = {'true_y': y[idx_train], 'pred_y': output[idx_train].argmax(1)}
                tr_acc = accuracy_evaluator.evaluate()
                #default to nan if there is no test set to measure
                te_loss = te_acc = float('nan')
                if idx_test is not None:
                    te_loss = loss_function(output[idx_test], y[idx_test]).item()
                    accuracy_evaluator.data = {'true_y': y[idx_test], 'pred_y': output[idx_test].argmax(1)}
                    te_acc = accuracy_evaluator.evaluate()

            #save this epoch's results to history
            self.history['epoch'].append(epoch + 1)
            self.history['train_loss'].append(tr_loss)
            self.history['train_acc'].append(tr_acc)
            self.history['test_loss'].append(te_loss)
            self.history['test_acc'].append(te_acc)

            #print progress every 10 epochs and at the end
            if epoch % 10 == 0 or epoch == self.max_epoch - 1:
                print('Epoch:', epoch + 1, 'Train Loss: %.4f' % tr_loss, 'Train Acc: %.4f' % tr_acc,
                      'Test Loss: %.4f' % te_loss, 'Test Acc: %.4f' % te_acc)

    def test(self, X, adj, idx_test):
        #predicts the class of the test nodes
        nn.Module.train(self, False)       #evaluation mode
        with torch.no_grad():                    #no gradients needed
            output = self.forward(X, adj)
        # pick the class with the highest score for each test node
        return output[idx_test].argmax(1)

    def run(self):
        #Entry point called by the setting class: trains on the training nodes then predicts the test nodes
        print('method running...')
        graph = self.data['graph']
        X, y, adj = graph['X'], graph['y'], graph['utility']['A']
        idx_train = self.data['train_test']['idx_train']
        idx_test = self.data['train_test']['idx_test']
        print('--start training...')
        # the test nodes are only *monitored* each epoch (for the learning curves);
        # their labels are never used to update the weights
        self.train(X, y, adj, idx_train, idx_test)
        print('--start testing...')
        pred_y = self.test(X, adj, idx_test)
        return {'pred_y': pred_y, 'true_y': y[idx_test], 'history': self.history}
