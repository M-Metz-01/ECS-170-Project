
#imports
import os
import io
import re
import zipfile
import numpy as np


# finds a GloVe file for the given dimension inside a folder (searches sub folders too)
# works with the unzipped .txt file or the .zip file directly (no need to unzip the 5GB files)
def split_contractions(tokens):
    #GloVe 2024 splits contractions like the Penn Treebank: "don't" -> "do" "n't", "it's" -> "it" "'s"
    #so our words match the GloVe vocab, we split them the same way
    out = []
    for t in tokens:
        if t.endswith("n't") and len(t) > 3:
            out += [t[:-3], "n't"]
        elif "'" in t and not t.startswith("'"):
            i = t.index("'")
            out += [t[:i], t[i:]]
        else:
            out.append(t)
    return out


def _file_dim(path):
    #opens a file and returns how many numbers are on its first line (= the vector size), or None if it isn't a GloVe file
    try:
        with _open_lines(path, quiet=True) as f:
            for _ in range(3):
                parts = f.readline().rstrip().split(' ')
                if len(parts) < 10:
                    continue
                n = 0
                for p in reversed(parts):     #count the numbers at the end of the line
                    try:
                        float(p)
                        n += 1
                    except ValueError:
                        break
                return n if n >= 10 else None
    except Exception:
        return None
    return None


def find_glove_file(folder, dim):
    '''
    finds the GloVe file with vectors of size dim inside folder (sub folders too), whatever the file is called
    each candidate file (.txt, .zip or no extension) is opened and the numbers on its first line are counted
    the text_classification and text_generation data folders are skipped
    '''
    matches = []
    for root, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs if d.lower() not in ('text_classification', 'text_generation')]
        for name in files:
            low = name.lower()
            if name.startswith('.') or not (low.endswith('.txt') or low.endswith('.zip') or '.' not in name):
                continue
            path = os.path.join(root, name)
            if os.path.getsize(path) < 1000000:     #real GloVe files are hundreds of MB
                continue
            if _file_dim(path) == dim:
                matches.append(path)
    if not matches:
        raise FileNotFoundError('could not find a GloVe file with %d-number vectors in %s '
                                '(put the zip or the unzipped .txt file in that folder)' % (dim, folder))
    #prefer the unzipped text file (faster to read) over the zip
    matches.sort(key=lambda p: (p.lower().endswith('.zip'), len(p)))
    print('using GloVe file:', matches[0])
    return matches[0]


def _open_lines(path, quiet=False):
    #returns a line iterator over the GloVe text, either from the .txt or from the first .txt inside the .zip
    if path.lower().endswith('.zip'):
        zf = zipfile.ZipFile(path)
        members = [m for m in zf.namelist() if not m.endswith('/') and not m.lower().endswith('.md')]
        members.sort(key=lambda m: (not m.lower().endswith('.txt'), m))
        if not quiet:
            print('reading', members[0], 'from inside', path)
        return io.TextIOWrapper(zf.open(members[0]), encoding='utf-8', errors='ignore')
    return open(path, 'r', encoding='utf-8', errors='ignore')


def load_glove_matrix(path, vocab, dim, cache_path=None, seed=2):
    '''
    builds an embedding matrix of shape (len(vocab), dim) where row i is the GloVe vector of vocab[i]
    only words in our vocab are kept, so even the 300d file fits in memory
    words that GloVe doesn't have get small random vectors; index 0 (padding) stays all zeros
    '''
    #reuse a cached matrix if it was built before for the exact same vocab
    if cache_path is not None and os.path.exists(cache_path):
        cached = np.load(cache_path, allow_pickle=True)
        if list(cached['vocab']) == list(vocab) and cached['matrix'].shape[1] == dim:
            print('loaded cached GloVe matrix from', cache_path)
            return cached['matrix']

    print('loading GloVe vectors from', path, '(this can take a few minutes for the big files) ...')
    word_to_idx = {w: i for i, w in enumerate(vocab)}
    matrix = np.zeros((len(vocab), dim), dtype=np.float32)
    found = np.zeros(len(vocab), dtype=bool)

    with _open_lines(path) as f:
        for line in f:
            parts = line.rstrip().split(' ')
            if len(parts) <= dim:
                continue    #header line or broken line
            #the last dim entries are the numbers; everything before them is the word
            word = parts[0] if len(parts) == dim + 1 else ' '.join(parts[:-dim])
            idx = word_to_idx.get(word)
            if idx is None or found[idx]:
                continue
            try:
                matrix[idx] = np.asarray(parts[-dim:], dtype=np.float32)
                found[idx] = True
            except ValueError:
                continue

    #random vectors (same spread as the real GloVe vectors) for words GloVe doesn't know
    rng = np.random.RandomState(seed)
    std = matrix[found].std() if found.any() else 0.1
    missing = ~found
    missing[0] = False   #keep padding = 0
    matrix[missing] = rng.normal(0, std, size=(missing.sum(), dim)).astype(np.float32)
    matrix[0] = 0.0
    print('GloVe coverage: %d / %d vocab words found' % (found.sum(), len(vocab)))

    if cache_path is not None:
        np.savez(cache_path, vocab=np.array(vocab, dtype=object), matrix=matrix)
    return matrix
