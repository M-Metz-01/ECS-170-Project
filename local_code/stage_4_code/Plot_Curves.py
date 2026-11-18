
#imports
import math
import matplotlib
matplotlib.use('Agg')   #save plots to files without opening a window
import matplotlib.pyplot as plt


def _has_values(values):
    return any(not (isinstance(v, float) and math.isnan(v)) for v in values)


def plot_convergence(history, save_path, title='', test_label='testing', acc_label='accuracy'):
    #draws training/testing loss (left) and training/testing accuracy (right) and saves the figure
    #curves with no values (e.g. no held-out set for text generation) are skipped
    ep = history['epoch']
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ep, history['train_loss'], label='training loss')
    if _has_values(history['test_loss']):
        ax[0].plot(ep, history['test_loss'], label=test_label + ' loss')
    ax[0].set_xlabel('epoch'); ax[0].set_ylabel('loss'); ax[0].set_title('Loss convergence')
    ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[1].plot(ep, history['train_acc'], label='training ' + acc_label)
    if _has_values(history['test_acc']):
        ax[1].plot(ep, history['test_acc'], label=test_label + ' ' + acc_label)
    ax[1].set_xlabel('epoch'); ax[1].set_ylabel(acc_label); ax[1].set_title(acc_label.capitalize() + ' convergence')
    ax[1].legend(); ax[1].grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_compare(histories, save_path, key='test_acc', ylabel='testing accuracy', title=''):
    #draws one curve per model (e.g. RNN vs LSTM vs GRU) on the same plot so they can be compared
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, h in histories.items():
        ax.plot(h['epoch'], h[key], label=name)
    ax.set_xlabel('epoch'); ax.set_ylabel(ylabel); ax.set_title(title)
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
