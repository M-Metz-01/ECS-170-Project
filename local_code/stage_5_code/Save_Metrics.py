
#imports
import csv
import os


def save_metrics(scores, dataset_name, csv_path):
    #saves the evaluation scores (accuracy, precision, recall, f1) for one dataset into a csv file
    #every script adds its own row, so after running all three there's one table with cora, citeseer and pubmed
    #if the dataset already has a row (from an earlier run) it gets replaced instead of added twice
    rows = []
    if os.path.exists(csv_path):
        with open(csv_path, 'r', newline='') as f:
            rows = [r for r in csv.DictReader(f) if r['dataset'] != dataset_name]

    #round the numbers so the file is easier to read
    new_row = {'dataset': dataset_name}
    for k, v in scores.items():
        new_row[k] = '%.4f' % v
    rows.append(new_row)

    #keep the rows in the same order every time
    order = {'cora': 0, 'citeseer': 1, 'pubmed': 2}
    rows.sort(key=lambda r: order.get(r['dataset'], 99))

    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(new_row.keys()))
        writer.writeheader()
        writer.writerows(rows)
