
#imports
from local_code.base_class.dataset import dataset
from local_code.stage_4_code.GloVe_Loader import split_contractions
from collections import Counter
import numpy as np
import os
import re


def tokenize(text):
    #lower-cases the text, removes html line breaks, and splits it into words (GloVe 2024 vectors are uncased)
    text = text.lower().replace('<br />', ' ').replace('<br/>', ' ').replace('<br>', ' ')
    return split_contractions(re.findall(r"[a-z0-9]+(?:'[a-z]+)?|[!?]", text))


# loads the text classification dataset (movie reviews) from folders laid out like:
#   text_classification/train/neg/*.txt   text_classification/train/pos/*.txt
#   text_classification/test/neg/*.txt    text_classification/test/pos/*.txt
# each sub folder of train/ is one class (sorted by name, so neg = 0 and pos = 1)
class Dataset_Loader_Classification(dataset):
    data = None
    dataset_source_folder_path = None    # e.g. '../../data/stage_4_data/text_classification/'
    max_len = 250                        # num of words kept per review (longer ones are cut, shorter ones padded)
    max_vocab = 30000                    # keep only the most frequent words from the training set
    min_freq = 2                         # words seen fewer times than this become <unk>

    PAD, UNK = '<pad>', '<unk>'          # index 0 and 1 in the vocab

    def __init__(self, dName=None, dDescription=None):
        super().__init__(dName, dDescription)

    def _read_split(self, split):
        #reads every review file in one split; returns list of token lists and list of labels
        split_dir = os.path.join(self.dataset_source_folder_path, split)
        classes = sorted(d for d in os.listdir(split_dir)
                         if os.path.isdir(os.path.join(split_dir, d)) and not d.startswith('.'))
        texts, labels = [], []
        for label, cls in enumerate(classes):
            cls_dir = os.path.join(split_dir, cls)
            for name in sorted(os.listdir(cls_dir)):
                if name.startswith('.'):
                    continue
                with open(os.path.join(cls_dir, name), 'r', encoding='utf-8', errors='ignore') as f:
                    texts.append(tokenize(f.read()))
                labels.append(label)
        return texts, np.array(labels, dtype=np.int64), classes

    def _encode(self, texts, word_to_idx):
        #turns token lists into a padded (N, max_len) array of word indices plus the real length of each review
        X = np.zeros((len(texts), self.max_len), dtype=np.int64)   #0 = <pad>
        lengths = np.zeros(len(texts), dtype=np.int64)
        for i, toks in enumerate(texts):
            ids = [word_to_idx.get(w, 1) for w in toks[:self.max_len]]
            if not ids:
                ids = [1]
            X[i, :len(ids)] = ids
            lengths[i] = len(ids)
        return X, lengths

    def load(self):
        #returns {'train': {'X','y','len'}, 'test': {'X','y','len'}, 'vocab': list of words, 'classes': list}
        print('loading text classification data from ' + self.dataset_source_folder_path + ' ...')
        train_texts, y_train, classes = self._read_split('train')
        test_texts, y_test, _ = self._read_split('test')

        #build the vocab from the training reviews only
        counts = Counter(w for toks in train_texts for w in toks)
        words = [w for w, c in counts.most_common(self.max_vocab) if c >= self.min_freq]
        vocab = [self.PAD, self.UNK] + words
        word_to_idx = {w: i for i, w in enumerate(vocab)}

        X_train, len_train = self._encode(train_texts, word_to_idx)
        X_test, len_test = self._encode(test_texts, word_to_idx)
        print('classes:', classes, '| train:', X_train.shape, '| test:', X_test.shape, '| vocab size:', len(vocab))
        print('average review length (words): %.1f' % np.mean([len(t) for t in train_texts]))

        return {'train': {'X': X_train, 'y': y_train, 'len': len_train},
                'test': {'X': X_test, 'y': y_test, 'len': len_test},
                'vocab': vocab, 'classes': classes}
