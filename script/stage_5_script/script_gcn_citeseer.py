
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from local_code.stage_5_code.Dataset_Loader_Node_Classification import Dataset_Loader
from local_code.stage_5_code.Method_GCN import Method_GCN
from local_code.stage_5_code.Result_Saver import Result_Saver
from local_code.stage_5_code.Setting_Train_Test import Setting_Train_Test
from local_code.stage_5_code.Evaluate_Metrics import Evaluate_Metrics
from local_code.stage_5_code.Plot_Curves import plot_convergence
from local_code.stage_5_code.Save_Metrics import save_metrics
import numpy as np
import torch

#---- parameter section -------------------------------
np.random.seed(2)
torch.manual_seed(2)
DATASET = 'citeseer'
#------------------------------------------------------

# ---- objection initialization section ---------------
data_obj = Dataset_Loader(seed=2, dName=DATASET, dDescription='')
data_obj.dataset_name = DATASET
data_obj.dataset_source_folder_path = '../../data/stage_5_data/' + DATASET

# 2 layer GCN: 3703 features -> 16 hidden -> 6 classes, dropout 0.5, adam lr 0.01, weight decay 5e-4, 200 epochs
method_obj = Method_GCN('GCN ' + DATASET, '', input_dim=3703, num_classes=6, hidden_sizes=[16],
                        dropout=0.5, learning_rate=0.01, weight_decay=5e-4, max_epoch=200)

result_obj = Result_Saver('saver', '')
result_obj.result_destination_folder_path = '../../result/stage_5_result/GCN_' + DATASET + '_'
result_obj.result_destination_file_name = 'prediction_result'
result_obj.fold_count = 'baseline'

setting_obj = Setting_Train_Test('random 20 train nodes per class', '')
evaluate_obj = Evaluate_Metrics('multiclass metrics', '')
# ------------------------------------------------------

# ---- running section ---------------------------------
print('************ Start ************')
setting_obj.prepare(data_obj, method_obj, result_obj, evaluate_obj)
setting_obj.print_setup_summary()
scores = setting_obj.load_run_save_evaluate()
print('************ Overall Performance (testing set) ************')
for k, v in scores.items():
    print('%-20s %.4f' % (k, v))
plot_convergence(method_obj.history, '../../result/stage_5_result/' + DATASET + '_convergence.png',
                 'GCN on ' + DATASET + ' (2 layers, 16 hidden units)')
print('learning curves saved to result/stage_5_result/' + DATASET + '_convergence.png')
#save the scores to a csv file (one row per dataset)
save_metrics(scores, DATASET, '../../result/stage_5_result/gcn_results.csv')
print('scores saved to result/stage_5_result/gcn_results.csv')
print('************ Finish ************')
# ------------------------------------------------------
