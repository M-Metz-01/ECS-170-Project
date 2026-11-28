'''
Setting for the graph datasets: the loader already picks the train and test nodes,
so here we just load, train, save and evaluate.
'''

#imports
from local_code.base_class.setting import setting


class Setting_Train_Test(setting):

    def load_run_save_evaluate(self):
        #load the graph and the train/test node indices
        loaded_data = self.dataset.load()

        #train on the training nodes and predict the test nodes
        self.method.data = loaded_data
        learned_result = self.method.run()

        #save the predictions
        self.result.data = learned_result
        self.result.save()

        #score the predictions
        self.evaluate.data = learned_result
        return self.evaluate.evaluate()
