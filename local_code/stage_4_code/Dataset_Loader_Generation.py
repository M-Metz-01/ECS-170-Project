
#imports
from local_code.base_class.dataset import dataset
from local_code.stage_4_code.GloVe_Loader import split_contractions
import numpy as np
import csv
import os
import re


def tokenize(text):
    #lower-cases and splits a joke/story into words and punctuation marks (punctuation is kept so the generated text reads well)
    return split_contractions(re.findall(r"[a-z0-9]+(?:'[a-z]+)?|[^\sa-z0-9]", text.lower()))


def detokenize(tokens):
    #joins tokens back into a sentence, without spaces before punctuation, and re-joins contractions ("do n't" -> "don't")
    text = ' '.join(tokens)
    text = re.sub(r" (n't|'[a-z]+)\b", r"\1", text)
    text = re.sub(r" ([.,!?;:%)\]}])", r"\1", text)
    text = re.sub(r"([(\[{$]) ", r"\1", text)
    return text


# loads the text generation dataset (one short joke / story per row)
# works with a csv file with a header like "ID","Joke" (the text is taken from the last column)
# or a plain text file with one story per line
class Dataset_Loader_Generation(dataset):
    data = None
    dataset_source_folder_path = None    # e.g. '../../data/stage_4_data/text_generation/'
    dataset_source_file_name = None      # file name inside that folder; None = use the only file there
    max_len = 60                         # longest joke kept, in tokens (longer ones are cut)
    min_freq = 1                         # keep every word, so the model can reproduce the training jokes

    PAD, UNK, EOS = '<pad>', '<unk>', '<eos>'   # index 0, 1, 2 in the vocab

    def __init__(self, dName=None, dDescription=None):
        super().__init__(dName, dDescription)

    def _find_file(self):
        folder = self.dataset_source_folder_path
        if self.dataset_source_file_name is not None:
            return os.path.join(folder, self.dataset_source_file_name)
        #use the file called "data" if there is one, otherwise the first file that isn't a readme/word doc
        if os.path.isfile(os.path.join(folder, 'data')):
            return os.path.join(folder, 'data')
        files = [f for f in sorted(os.listdir(folder))
                 if not f.startswith('.') and os.path.isfile(os.path.join(folder, f))
                 and not f.lower().startswith('readme') and not f.lower().endswith(('.docx', '.doc', '.pdf', '.md'))]
        if not files:
            raise FileNotFoundError('no text generation file found in ' + folder)
        return os.path.join(folder, files[0])

    def _read_texts(self, path):
        #reads all the jokes from the file as raw strings
        with open(path, 'r', encoding='utf-8', errors='ignore') as f:
            raw = f.read()
        first_line = raw.split('\n', 1)[0].lower()
        texts = []
        #csv with a header row (e.g. ID,Joke) -> take the last column
        if ',' in first_line and ('joke' in first_line or 'id' in first_line or 'text' in first_line):
            rows = list(csv.reader(raw.splitlines()))
            for row in rows[1:]:
                if row and row[-1].strip():
                    texts.append(row[-1].strip())
        else:
            texts = [line.strip() for line in raw.splitlines() if line.strip()]
        return texts

    def load(self):
        #returns {'X': (N, max_len) inputs, 'y': (N, max_len) next-word targets, 'vocab', 'texts': token lists}
        path = self._find_file()
        print('loading text generation data from ' + path + ' ...')
        texts = [tokenize(t)[:self.max_len] for t in self._read_texts(path)]
        texts = [t for t in texts if len(t) >= 4]   #need at least 3 start words + 1 word to predict

        counts = {}
        for toks in texts:
            for w in toks:
                counts[w] = counts.get(w, 0) + 1
        words = sorted((w for w, c in counts.items() if c >= self.min_freq), key=lambda w: (-counts[w], w))
        vocab = [self.PAD, self.UNK, self.EOS] + words
        word_to_idx = {w: i for i, w in enumerate(vocab)}

        #each joke becomes: input = w1 .. wn, target = w2 .. wn <eos>  (predict the next word at every position)
        N = len(texts)
        X = np.zeros((N, self.max_len), dtype=np.int64)
        y = np.zeros((N, self.max_len), dtype=np.int64)    #0 = padding, ignored by the loss
        lengths = np.zeros(N, dtype=np.int64)
        for i, toks in enumerate(texts):
            ids = [word_to_idx.get(w, 1) for w in toks] + [2]
            X[i, :len(ids) - 1] = ids[:-1]
            y[i, :len(ids) - 1] = ids[1:]
            lengths[i] = len(ids) - 1
        print('num of jokes:', N, '| vocab size:', len(vocab), '| average length: %.1f tokens' % lengths.mean())
        return {'X': X, 'y': y, 'len': lengths, 'vocab': vocab, 'texts': texts}
