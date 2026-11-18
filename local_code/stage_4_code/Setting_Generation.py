
#imports
from local_code.base_class.setting import setting


# text generation: train the language model on all the jokes, generate a story for each set of
# start words, then compare the generated stories with the training data
class Setting_Generation(setting):
    start_phrases = ['what did the', 'why did the', 'how many people']   #each one is 3 start words

    def load_run_save_evaluate(self):
        loaded_data = self.dataset.load()

        #train
        self.method.data = loaded_data
        learned_result = self.method.run()

        #generate one story per start phrase
        generated = []
        for phrase in self.start_phrases:
            tokens, text = self.method.generate(phrase)
            generated.append((phrase, tokens, text))
        learned_result['generated'] = generated

        #compare with the training data
        self.evaluate.data = {'generated': generated, 'train_texts': loaded_data['texts']}
        scores = self.evaluate.evaluate()
        learned_result['generation_eval'] = scores

        #save everything
        self.result.data = learned_result
        self.result.save()
        return scores
