
#imports
from local_code.base_class.evaluate import evaluate
from local_code.stage_4_code.Dataset_Loader_Generation import detokenize
import difflib


# compares each generated story with the training data
#   closest_training_joke : the training joke most similar to the generated one
#   similarity            : 0-1 word-level similarity to that joke (1 = identical)
#   exact_copy            : the generated story is word-for-word a training joke
#   start_in_training     : some training joke starts with the same 3 words
#   bigrams_seen          : fraction of the generated word pairs that also appear somewhere in the training data
class Evaluate_Generation(evaluate):
    data = None     # {'generated': [(start_words, tokens, text), ...], 'train_texts': [token lists]}

    def evaluate(self):
        train = self.data['train_texts']
        train_set = set(tuple(t) for t in train)
        train_bigrams = set()
        for t in train:
            train_bigrams.update(zip(t, t[1:]))

        results = []
        for start, tokens, text in self.data['generated']:
            k = len(start.split()) if isinstance(start, str) else len(start)
            #only compare against jokes that share at least the first word, falls back to all jokes
            candidates = [t for t in train if t[:1] == tokens[:1]] or train
            best, best_ratio = None, -1.0
            for t in candidates:
                r = difflib.SequenceMatcher(None, tokens, t, autojunk=False).ratio()
                if r > best_ratio:
                    best, best_ratio = t, r
            bigrams = list(zip(tokens, tokens[1:]))
            results.append({
                'start_words': start,
                'generated': text,
                'closest_training_joke': detokenize(best) if best else '',
                'similarity': best_ratio,
                'exact_copy': tuple(tokens) in train_set,
                'start_in_training': any(t[:k] == tokens[:k] for t in train),
                'bigrams_seen': sum(b in train_bigrams for b in bigrams) / max(1, len(bigrams)),
            })
        return results
