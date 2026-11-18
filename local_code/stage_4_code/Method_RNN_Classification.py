
#imports
from local_code.base_class.method import method
from local_code.stage_4_code.Evaluate_Accuracy import Evaluate_Accuracy
from local_code.stage_4_code.GloVe_Loader import find_glove_file, load_glove_matrix
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
import numpy as np
import os


def make_rnn(rnn_type, input_size, hidden_size, num_layers, bidirectional, dropout):
    #builds a plain RNN, LSTM or GRU layer with the same settings
    cls = {'rnn': nn.RNN, 'lstm': nn.LSTM, 'gru': nn.GRU}[rnn_type]
    return cls(input_size, hidden_size, num_layers=num_layers, batch_first=True,
               bidirectional=bidirectional, dropout=dropout if num_layers > 1 else 0.0)


# RNN text classifier: word indices -> GloVe embeddings -> RNN/LSTM/GRU -> fully connected -> class scores
# the vocab comes from the dataset, so the layers are built in run() once the data is loaded
class Method_RNN_Classification(method, nn.Module):
    data = None

    # default parameters (the script overrides these)
    rnn_type = 'lstm'                     #rnn | lstm | gru
    embedding_dim = 100                   #must match the GloVe file (50, 100, 200 or 300)
    glove_folder = None                   #folder with the GloVe files (None = random embeddings, no GloVe)
    glove_cache = None                    #where to save the small GloVe matrix so later runs load fast
    freeze_embedding = False              #True = keep the GloVe vectors fixed during training
    hidden_size = 128                     #size of the RNN hidden state
    num_layers = 1                        #num of stacked RNN layers
    bidirectional = True                  #read the review forwards and backwards
    pooling = 'last'                      #last | mean | max  (how the RNN outputs are turned into one vector)
    num_classes = 2                       #pos / neg
    hidden_sizes = []                     #extra fully connected layers before the output layer
    dropout = 0.3                         #dropout on the embeddings and before the output layer
    max_epoch = 10                        #num of training epochs
    batch_size = 64                       #num of reviews per mini-batch
    eval_batch_size = 500                 #num of reviews per batch when predicting
    learning_rate = 1e-3                  #optimizer learning rate
    optimizer_name = 'adam'               #adam | adamw | sgd_momentum | rmsprop
    weight_decay = 0.0                    #weight decay passed to the optimizer
    grad_clip = 5.0                       #clip gradients to this norm (stops exploding gradients, mostly for the plain RNN)
    device = None                         #None = use a cuda GPU if there is one, otherwise the cpu
    seed = 2                              #random seed
    history = None                        #loss/accuracy for each epoch, filled in during training

    def __init__(self, mName, mDescription, **kwargs):
        method.__init__(self, mName, mDescription)
        nn.Module.__init__(self)
        for k, v in kwargs.items():
            setattr(self, k, v)
        if self.device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

    def _build(self, vocab):
        #builds the embedding, recurrent and output layers for the given vocab
        torch.manual_seed(self.seed)
        self.embedding = nn.Embedding(len(vocab), self.embedding_dim, padding_idx=0)
        if self.glove_folder is not None:
            path = find_glove_file(self.glove_folder, self.embedding_dim)
            matrix = load_glove_matrix(path, vocab, self.embedding_dim, cache_path=self.glove_cache)
            self.embedding.weight.data.copy_(torch.from_numpy(matrix))
        self.embedding.weight.requires_grad = not self.freeze_embedding

        self.emb_dropout = nn.Dropout(self.dropout)
        self.rnn = make_rnn(self.rnn_type, self.embedding_dim, self.hidden_size, self.num_layers,
                            self.bidirectional, self.dropout)
        prev = self.hidden_size * (2 if self.bidirectional else 1)
        fc = []
        for h in self.hidden_sizes:
            fc += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(self.dropout)]
            prev = h
        fc += [nn.Dropout(self.dropout), nn.Linear(prev, self.num_classes)]
        self.classifier = nn.Sequential(*fc)
        self.to(self.device)

    def forward(self, x, lengths):
        #x: (batch, max_len) word indices, lengths: real length of each review
        emb = self.emb_dropout(self.embedding(x))
        #packing makes the RNN skip the padding, so the last hidden state is the real last word
        packed = pack_padded_sequence(emb, lengths.cpu().clamp(min=1), batch_first=True, enforce_sorted=False)
        out, h = self.rnn(packed)
        if self.rnn_type == 'lstm':
            h = h[0]                      #LSTM returns (hidden state, cell state)
        if self.pooling == 'last':
            #final hidden state of the top layer (both directions joined if bidirectional)
            feat = torch.cat([h[-2], h[-1]], dim=1) if self.bidirectional else h[-1]
        else:
            out, _ = pad_packed_sequence(out, batch_first=True)          #(batch, longest, hidden)
            mask = (torch.arange(out.shape[1], device=out.device)[None, :] < lengths.to(out.device)[:, None])
            if self.pooling == 'mean':
                feat = (out * mask[:, :, None]).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
            else:  #max
                feat = out.masked_fill(~mask[:, :, None], -1e9).max(1).values
        return self.classifier(feat)

    def _optimizer(self):
        p = [q for q in self.parameters() if q.requires_grad]
        lr, wd = self.learning_rate, self.weight_decay
        return {
            'adam': lambda: torch.optim.Adam(p, lr=lr, weight_decay=wd),
            'adamw': lambda: torch.optim.AdamW(p, lr=lr, weight_decay=wd),
            'sgd_momentum': lambda: torch.optim.SGD(p, lr=lr, momentum=0.9, weight_decay=wd),
            'rmsprop': lambda: torch.optim.RMSprop(p, lr=lr, weight_decay=wd),
        }[self.optimizer_name]()

    def _predict_scores(self, X, L):
        #class scores for every review, a batch at a time
        nn.Module.train(self, False)
        out = []
        with torch.no_grad():
            for i in range(0, X.shape[0], self.eval_batch_size):
                out.append(self.forward(X[i:i + self.eval_batch_size].to(self.device),
                                        L[i:i + self.eval_batch_size]).cpu())
        return torch.cat(out)

    def train(self, X, y, L, X_val=None, y_val=None, L_val=None):
        #trains for max_epoch epochs and records loss/accuracy in history
        #(nn.Module.train(mode) is replaced by this template train(), so modes are switched with nn.Module.train(self, ...))
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        optimizer = self._optimizer()
        loss_fn = nn.CrossEntropyLoss()
        acc_eval = Evaluate_Accuracy('training evaluator', '')
        self.history = {'epoch': [], 'train_loss': [], 'train_acc': [], 'test_loss': [], 'test_acc': []}
        n = X.shape[0]

        for epoch in range(self.max_epoch):
            nn.Module.train(self, True)
            perm = torch.randperm(n)
            total, correct = 0.0, 0
            for i in range(0, n, self.batch_size):
                idx = perm[i:i + self.batch_size]
                xb, yb, lb = X[idx].to(self.device), y[idx].to(self.device), L[idx]
                logits = self.forward(xb, lb)
                loss = loss_fn(logits, yb)
                optimizer.zero_grad()
                loss.backward()
                if self.grad_clip:
                    nn.utils.clip_grad_norm_(self.parameters(), self.grad_clip)
                optimizer.step()
                total += loss.item() * len(idx)
                correct += (logits.argmax(1) == yb).sum().item()

            te_loss = te_acc = float('nan')
            if X_val is not None:
                lg = self._predict_scores(X_val, L_val)
                te_loss = loss_fn(lg, y_val).item()
                acc_eval.data = {'true_y': y_val, 'pred_y': lg.argmax(1)}
                te_acc = acc_eval.evaluate()
            self.history['epoch'].append(epoch + 1)
            self.history['train_loss'].append(total / n)
            self.history['train_acc'].append(correct / n)
            self.history['test_loss'].append(te_loss)
            self.history['test_acc'].append(te_acc)
            print('Epoch:', epoch + 1, 'Train Loss: %.4f' % (total / n), 'Train Acc: %.4f' % (correct / n),
                  'Test Loss: %.4f' % te_loss, 'Test Acc: %.4f' % te_acc)

    def test(self, X, L):
        return self._predict_scores(X, L).argmax(1)

    def run(self):
        #entry point called by the setting: build the model for this vocab, train, then predict the test set
        print('method running...')
        self._build(self.data['vocab'])
        t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.long)
        tr, te = self.data['train'], self.data['test']
        print('--start training...')
        # the test set is only monitored each epoch for the learning curves; it never updates the weights
        self.train(t(tr['X']), t(tr['y']), t(tr['len']), t(te['X']), t(te['y']), t(te['len']))
        print('--start testing...')
        pred_y = self.test(t(te['X']), t(te['len']))
        return {'pred_y': pred_y, 'true_y': te['y'], 'history': self.history}
