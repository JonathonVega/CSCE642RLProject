"""Shared CSV, output directory and atomic pickle helpers."""
import csv
import pickle


def append(path, row):
    exists = path.exists()
    with path.open('a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def save(path, data):
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('wb') as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(path)


def fresh(path):
    if path.exists() and any(path.iterdir()):
        raise ValueError(f'Output folder is not empty: {path}. Use a new folder or --resume.')
    path.mkdir(parents=True, exist_ok=True)


