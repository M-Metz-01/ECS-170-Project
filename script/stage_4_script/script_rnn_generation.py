
import sys, os, csv
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from local_code.stage_4_code.Dataset_Loader_Generation import Dataset_Loader_Generation
from local_code.stage_4_code.Method_RNN_Generation import Method_RNN_Generation
from local_code.stage_4_code.Result_Saver import Result_Saver
from local_code.stage_4_code.Setting_Generation import Setting_Generation
from local_code.stage_4_code.Evaluate_Generation import Evaluate_Generation
from local_code.stage_4_code.Plot_Curves import plot_convergence, plot_compare
import numpy as np
import torch

# usage:  python script_rnn_generation.py               -> runs rnn, lstm and gru (step 4-4 and 4-5)
#         python script_rnn_generation.py lstm          -> runs only one cell type
#         python script_rnn_generation.py all 100       -> second argument = GloVe dimension (50, 100, 200, 300)

#---- parameter section -------------------------------
np.random.seed(2)
torch.manual_seed(2)
CELLS = ['rnn', 'lstm', 'gru'] if len(sys.argv) < 2 or sys.argv[1] == 'all' else [sys.argv[1].lower()]
GLOVE_DIM = int(sys.argv[2]) if len(sys.argv) > 2 else 100
DATA = '../../data/stage_4_data/'
OUT = '../../result/stage_4_result/'
os.makedirs(OUT, exist_ok=True)

#the three starting words for each generated story (change these to whatever you want)
#the first four are common openings in the jokes dataset; the last one isn't in the dataset (the ReadMe asks for both kinds)
START_PHRASES = ['what did the', 'why did the', 'did you hear', 'how do you', 'my cat wants']

MODEL_SETTINGS = dict(
    embedding_dim=GLOVE_DIM,
    glove_folder=DATA,
    glove_cache=OUT + 'glove_cache_generation_%dd.npz' % GLOVE_DIM,
    hidden_size=256,
    num_layers=2,
    dropout=0.2,
    max_epoch=60,
    batch_size=32,
    learning_rate=2e-3,
    max_generate=50,
    temperature=0.0,          #0 = greedy (most likely next word); try 0.7 for more varied stories
)
#------------------------------------------------------

histories, summary, report_lines = {}, [], []
for cell in CELLS:
    # ---- objection initialization section ---------------
    data_obj = Dataset_Loader_Generation('text generation', '')
    data_obj.dataset_source_folder_path = DATA + 'text_generation/'

    method_obj = Method_RNN_Generation(cell.upper() + ' generator', '', rnn_type=cell, **MODEL_SETTINGS)

    result_obj = Result_Saver('saver', '')
    result_obj.result_destination_folder_path = OUT + cell.upper() + '_generation_'
    result_obj.result_destination_file_name = 'result'
    result_obj.fold_count = 'glove%dd' % GLOVE_DIM

    setting_obj = Setting_Generation('train on all jokes, then generate', '')
    setting_obj.start_phrases = START_PHRASES
    evaluate_obj = Evaluate_Generation('compare with training data', '')
    # ------------------------------------------------------

    # ---- running section ---------------------------------
    print('************ Start: %s ************' % cell.upper())
    setting_obj.prepare(data_obj, method_obj, result_obj, evaluate_obj)
    setting_obj.print_setup_summary()
    results = setting_obj.load_run_save_evaluate()

    h = method_obj.history
    report_lines.append('==================== %s (final train loss %.4f, next-word acc %.4f, perplexity %.2f) ===================='
                        % (cell.upper(), h['train_loss'][-1], h['train_acc'][-1], h['train_perplexity'][-1]))
    for r in results:
        report_lines += ['start words      : ' + r['start_words'],
                         'generated        : ' + r['generated'],
                         'closest training : ' + r['closest_training_joke'],
                         'similarity %.3f | exact copy of a training joke: %s | start words in training: %s | word pairs seen in training: %.1f%%'
                         % (r['similarity'], r['exact_copy'], r['start_in_training'], 100 * r['bigrams_seen']),
                         '']
        summary.append(dict(model=cell.upper(), **r))
    print('\n'.join(report_lines[-(len(results) * 5 + 1):]))

    plot_path = OUT + 'generation_%s_convergence.png' % cell
    plot_convergence(h, plot_path, '%s text generation (GloVe %dd)' % (cell.upper(), GLOVE_DIM),
                     test_label='validation', acc_label='next-word accuracy')
    print('learning curves saved to', plot_path)
    histories[cell.upper()] = h
    # ------------------------------------------------------

if len(histories) > 1:
    plot_compare(histories, OUT + 'generation_compare_train_loss.png', 'train_loss', 'training loss',
                 'RNN vs LSTM vs GRU: text generation')
    plot_compare(histories, OUT + 'generation_compare_train_acc.png', 'train_acc', 'training next-word accuracy',
                 'RNN vs LSTM vs GRU: text generation')
with open(OUT + 'generated_stories.txt', 'w', encoding='utf-8') as f:
    f.write('\n'.join(report_lines))
with open(OUT + 'generation_results.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
    w.writeheader()
    w.writerows(summary)
print('generated stories saved to result/stage_4_result/generated_stories.txt')
print('************ Finish ************')
