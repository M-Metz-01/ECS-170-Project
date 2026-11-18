
import sys, os, csv
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from local_code.stage_4_code.Dataset_Loader_Classification import Dataset_Loader_Classification
from local_code.stage_4_code.Method_RNN_Classification import Method_RNN_Classification
from local_code.stage_4_code.Result_Saver import Result_Saver
from local_code.stage_4_code.Setting_Train_Test_Pre_Partitioned import Setting_Train_Test_Pre_Partitioned
from local_code.stage_4_code.Evaluate_Metrics import Evaluate_Metrics
from local_code.stage_4_code.Plot_Curves import plot_convergence, plot_compare
import numpy as np
import torch

# usage:  python script_rnn_classification.py            -> runs rnn, lstm and gru (step 4-2 to 4-5)
#         python script_rnn_classification.py lstm       -> runs only one cell type
#         python script_rnn_classification.py all 300    -> second argument = GloVe dimension (50, 100, 200, 300)

#---- parameter section -------------------------------
np.random.seed(2)
torch.manual_seed(2)
CELLS = ['rnn', 'lstm', 'gru'] if len(sys.argv) < 2 or sys.argv[1] == 'all' else [sys.argv[1].lower()]
GLOVE_DIM = int(sys.argv[2]) if len(sys.argv) > 2 else 100
DATA = '../../data/stage_4_data/'
OUT = '../../result/stage_4_result/'
os.makedirs(OUT, exist_ok=True)

#model settings shared by all three cell types (only rnn_type changes between runs)
MODEL_SETTINGS = dict(
    embedding_dim=GLOVE_DIM,
    glove_folder=DATA,                                       #GloVe files are searched for in data/stage_4_data/
    glove_cache=OUT + 'glove_cache_classification_%dd.npz' % GLOVE_DIM,
    freeze_embedding=False,
    hidden_size=128,
    num_layers=1,
    bidirectional=True,
    pooling='last',
    dropout=0.3,
    max_epoch=8,
    batch_size=64,
    learning_rate=1e-3,
)
#------------------------------------------------------

histories, summary = {}, []
for cell in CELLS:
    # ---- objection initialization section ---------------
    data_obj = Dataset_Loader_Classification('text classification', '')
    data_obj.dataset_source_folder_path = DATA + 'text_classification/'
    data_obj.max_len = 250

    method_obj = Method_RNN_Classification(cell.upper() + ' classifier', '', rnn_type=cell, **MODEL_SETTINGS)

    result_obj = Result_Saver('saver', '')
    result_obj.result_destination_folder_path = OUT + cell.upper() + '_classification_'
    result_obj.result_destination_file_name = 'prediction_result'
    result_obj.fold_count = 'glove%dd' % GLOVE_DIM

    setting_obj = Setting_Train_Test_Pre_Partitioned('pre-partitioned train/test', '')
    evaluate_obj = Evaluate_Metrics('multiclass metrics', '')
    # ------------------------------------------------------

    # ---- running section ---------------------------------
    print('************ Start: %s ************' % cell.upper())
    setting_obj.prepare(data_obj, method_obj, result_obj, evaluate_obj)
    setting_obj.print_setup_summary()
    scores = setting_obj.load_run_save_evaluate()
    print('************ Overall Performance (testing set): %s ************' % cell.upper())
    for k, v in scores.items():
        print('%-20s %.4f' % (k, v))
    plot_path = OUT + 'classification_%s_convergence.png' % cell
    plot_convergence(method_obj.history, plot_path, '%s text classification (GloVe %dd)' % (cell.upper(), GLOVE_DIM))
    print('learning curves saved to', plot_path)
    histories[cell.upper()] = method_obj.history
    summary.append(dict(model=cell.upper(), **scores))
    # ------------------------------------------------------

#compare the cell types
if len(histories) > 1:
    plot_compare(histories, OUT + 'classification_compare_test_acc.png', 'test_acc', 'testing accuracy',
                 'RNN vs LSTM vs GRU: text classification')
    plot_compare(histories, OUT + 'classification_compare_train_loss.png', 'train_loss', 'training loss',
                 'RNN vs LSTM vs GRU: training loss')
with open(OUT + 'classification_results.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
    w.writeheader()
    w.writerows(summary)
print('************ Summary ************')
for row in summary:
    print('%-5s accuracy %.4f  f1_macro %.4f' % (row['model'], row['accuracy'], row['f1_macro']))
print('results saved to result/stage_4_result/classification_results.csv')
print('************ Finish ************')
