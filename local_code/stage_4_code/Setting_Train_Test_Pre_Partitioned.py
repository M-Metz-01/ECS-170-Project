
#imports
from local_code.base_class.setting import setting


# text classification: the dataset already has a train and a test folder
class Setting_Train_Test_Pre_Partitioned(setting):

    def load_run_save_evaluate(self):
        #load both splits (and the vocab built from the training reviews)
        loaded_data = self.dataset.load()

        #train on the train split and predict the test split
        self.method.data = loaded_data
        learned_result = self.method.run()

        #save the predictions
        self.result.data = learned_result
        self.result.save()

        #score the predictions
        self.evaluate.data = learned_result
        return self.evaluate.evaluate()
