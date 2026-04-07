import json
import csv
import glob
import argparse

# Argument parser to handle command-line inputs
parser = argparse.ArgumentParser(description="Summarize accuracy from JSON files.")
parser.add_argument('--ckpt', type=str, required=True, help='Path to checkpoint directory')
args = parser.parse_args()
ckpt = args.ckpt

# List of dataset names
datasets = ['MultiArith', 'gsm8k', 'AddSub', 'AQuA', 'SingleEq', 'SVAMP']

# Store results
results = []

for dataset in datasets:
    # Use glob to find files like '*AddSub.json', '*SVAMP.json', etc.
    matched_files = glob.glob(f'{ckpt}/*{dataset}.json')
    if matched_files:
        filename = matched_files[0]  # Use the first match
        with open(filename, 'r') as f:
            data = json.load(f)
            try:
                accuracy = data['metadata']['accuracy'] * 100
                results.append((dataset, accuracy))
            except KeyError:
                print(f"Accuracy missing in {filename}")
    else:
        print(f"No matching file found for dataset: {dataset}")

# Compute average accuracy
average_accuracy = sum(acc for _, acc in results) / len(results) if results else 0
results.append(("Average", average_accuracy))

# Write to CSV
with open(f'{ckpt}/accuracy_summary.csv', 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(['Dataset', 'Accuracy'])
    writer.writerows(results)

print("Results written to accuracy_summary.csv")