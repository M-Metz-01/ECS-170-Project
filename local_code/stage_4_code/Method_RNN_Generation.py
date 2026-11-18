
#imports
from local_code.base_class.method import method
from local_code.stage_4_code.GloVe_Loader import find_glove_file, load_glove_matrix
from local_code.stage_4_code.Method_RNN_Classification import make_rnn
from local_code.stage_4_code.Dataset_Loader_Generation import tokenize, detokenize
import torch
from torch import nn
import numpy as np
import math


# RNN language model: given the words so far, predict the next word
# word indices -> GloVe embeddings -> RNN/LSTM/GRU -> fully connected -> score for every word in the vocab
class Method_RNN_Generation(method, nn.Module):
    data = None

    # default parameters (the script overrides these)
    rnn_type = 'lstm'                     #rnn | lstm | gru
    embedding_dim = 100                   #must match the GloVe file (50, 100, 200 or 300)
    glove_folder = None                   #folder with the GloVe files (None = random embeddings)
    glove_cache = None                    #where to save the small GloVe matrix so later runs load fast
    freeze_embedding = False              #True = keep the GloVe vectors fixed
    hidden_size = 256                     #size of the RNN hidden state
    num_layers = 2                        #num of stacked RNN layers
    dropout = 0.2                         #dropout between layers and before the output layer
    val_ratio = 0.0                       #fraction of jokes held out to monitor generalization (0 = train on all)
    max_epoch = 60                        #num of training epochs
    batch_size = 32                       #num of jokes per mini-batch
    learning_rate = 2e-3                  #optimizer learning rate
    weight_decay = 0.0
    grad_clip = 5.0                       #clip gradients to this norm
    max_generate = 50                     #max num of words to generate after the 3 start words
    temperature = 0.0                     #0 = always pick the most likely next word; >0 = sample (higher = more random)
    device = None
    seed = 2
    history = None

    def __init__(self, mName, mDescription, **kwargs):
        method.__init__(self, mName, mDescription)
        nn.Module.__init__(self)
        for k, v in kwargs.items():
            setattr(self, k, v)
        if self.device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

    def _build(self, vocab):
        torch.manual_seed(self.seed)
        self.vocab = vocab
        self.word_to_idx = {w: i for i, w in enumerate(vocab)}
        self.embedding = nn.Embedding(len(vocab), self.embedding_dim, padding_idx=0)
        if self.glove_folder is not None:
            path = find_glove_file(self.glove_folder, self.embedding_dim)
            matrix = load_glove_matrix(path, vocab, self.embedding_dim, cache_path=self.glove_cache)
            self.embedding.weight.data.copy_(torch.from_numpy(matrix))
        self.embedding.weight.requires_grad = not self.freeze_embedding
        self.rnn = make_rnn(self.rnn_type, self.embedding_dim, self.hidden_size, self.num_layers, False, self.dropout)
        self.drop = nn.Dropout(self.dropout)
        self.out = nn.Linear(self.hidden_size, len(vocab))
        self.to(self.device)

    def forward(self, x, h=None):
        #x: (batch, seq_len) word indices -> (batch, seq_len, vocab) next-word scores, plus the new hidden state
        out, h = self.rnn(self.drop(self.embedding(x)), h)
        return self.out(self.drop(out)), h

    def _epoch_stats(self, X, Y, loss_fn):
        #average loss and next-word accuracy over a set of jokes (no training)
        nn.Module.train(self, False)
        total, count, correct = 0.0, 0, 0
        with torch.no_grad():
            for i in range(0, X.shape[0], 256):
                xb, yb = X[i:i + 256].to(self.device), Y[i:i + 256].to(self.device)
                logits, _ = self.forward(xb)
                mask = yb != 0
                total += loss_fn(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1)).item() * mask.sum().item()
                correct += ((logits.argmax(-1) == yb) & mask).sum().item()
                count += mask.sum().item()
        return total / count, correct / count

    def train(self, X, Y, X_val=None, Y_val=None):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        optimizer = torch.optim.Adam([p for p in self.parameters() if p.requires_grad],
                                     lr=self.learning_rate, weight_decay=self.weight_decay)
        loss_fn = nn.CrossEntropyLoss(ignore_index=0)      #padding positions don't count
        self.history = {'epoch': [], 'train_loss': [], 'train_acc': [], 'test_loss': [], 'test_acc': [],
                        'train_perplexity': []}
        n = X.shape[0]
        for epoch in range(self.max_epoch):
            nn.Module.train(self, True)
            perm = torch.randperm(n)
            total, count, correct = 0.0, 0, 0
            for i in range(0, n, self.batch_size):
                idx = perm[i:i + self.batch_size]
                #cut the batch down to its longest joke to save time
                longest = int((Y[idx] != 0).sum(1).max())
                xb, yb = X[idx, :longest].to(self.device), Y[idx, :longest].to(self.device)
                logits, _ = self.forward(xb)
                loss = loss_fn(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1))
                optimizer.zero_grad()
                loss.backward()
                if self.grad_clip:
                    nn.utils.clip_grad_norm_(self.parameters(), self.grad_clip)
                optimizer.step()
                mask = yb != 0
                total += loss.item() * mask.sum().item()
                correct += ((logits.argmax(-1) == yb) & mask).sum().item()
                count += mask.sum().item()

            tr_loss, tr_acc = total / count, correct / count
            te_loss = te_acc = float('nan')
            if X_val is not None and X_val.shape[0] > 0:
                te_loss, te_acc = self._epoch_stats(X_val, Y_val, loss_fn)
            self.history['epoch'].append(epoch + 1)
            self.history['train_loss'].append(tr_loss)
            self.history['train_acc'].append(tr_acc)
            self.history['train_perplexity'].append(math.exp(min(tr_loss, 50)))
            self.history['test_loss'].append(te_loss)
            self.history['test_acc'].append(te_acc)
            print('Epoch:', epoch + 1, 'Train Loss: %.4f' % tr_loss, 'Next-word Acc: %.4f' % tr_acc,
                  'Perplexity: %.2f' % math.exp(min(tr_loss, 50)),
                  ('Val Loss: %.4f Val Acc: %.4f' % (te_loss, te_acc)) if X_val is not None else '')

    def generate(self, start_words, max_words=None, temperature=None):
        '''
        generates a story that starts with the given words (a string like "what did the" or a list of words)
        returns (generated tokens, generated text)
        '''
        max_words = self.max_generate if max_words is None else max_words
        temperature = self.temperature if temperature is None else temperature
        tokens = tokenize(start_words) if isinstance(start_words, str) else list(start_words)
        ids = [self.word_to_idx.get(w, 1) for w in tokens]
        unknown = [w for w in tokens if w not in self.word_to_idx]
        if unknown:
            print('warning: start word(s) not in the training vocab:', unknown)
        gen = torch.Generator().manual_seed(self.seed)

        nn.Module.train(self, False)
        with torch.no_grad():
            #feed the start words through the network to get the hidden state
            logits, h = self.forward(torch.tensor([ids], device=self.device))
            for _ in range(max_words):
                scores = logits[0, -1].cpu()
                scores[0] = scores[1] = -1e9                 #never generate <pad> or <unk>
                if temperature and temperature > 0:
                    next_id = torch.multinomial(torch.softmax(scores / temperature, 0), 1, generator=gen).item()
                else:
                    next_id = scores.argmax().item()
                if next_id == 2:                             #<eos> = end of the story
                    break
                tokens.append(self.vocab[next_id])
                logits, h = self.forward(torch.tensor([[next_id]], device=self.device), h)
        return tokens, detokenize(tokens)

    def run(self):
        #trains the language model on the jokes; generation is done afterwards by the setting
        print('method running...')
        self._build(self.data['vocab'])
        X = torch.as_tensor(self.data['X'], dtype=torch.long)
        Y = torch.as_tensor(self.data['y'], dtype=torch.long)
        X_val = Y_val = None
        if self.val_ratio > 0:
            perm = torch.randperm(X.shape[0], generator=torch.Generator().manual_seed(self.seed))
            n_val = int(X.shape[0] * self.val_ratio)
            X_val, Y_val = X[perm[:n_val]], Y[perm[:n_val]]
            X, Y = X[perm[n_val:]], Y[perm[n_val:]]
        print('--start training...')
        self.train(X, Y, X_val, Y_val)
        return {'history': self.history}
