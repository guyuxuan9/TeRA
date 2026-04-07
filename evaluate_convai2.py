import csv
import glob
import re
import json
from dotenv import load_dotenv

load_dotenv()
import argparse
from bert_score import BERTScorer

import evaluate

parser = argparse.ArgumentParser()
parser.add_argument('--path', type=str, default="none")
args = parser.parse_args()

_main_path = args.path
rouge = evaluate.load('rouge')
bertscore = BERTScorer(lang='en', device='cuda')
# bertscore = BERTScorer(model_type='microsoft/deberta-xlarge-mnli', device='cuda')
# _main_path = 'results_hira/Llama-2-7b-hf-convai2-lr=1.00e-03-_new_tuckervera_v4-d_init=1.0-factor_dim_in=4096-factor_dim_in=64exp_target_q_proj_v_proj-seed=36--2025-06-20-16-26-41'

meteor_scorer = evaluate.load('meteor')

DO_PRED_CLEAN = True



def evaluate_folder(main_path):
    results_csv_path = f'{main_path}/results.csv'
    paths = glob.glob(f'{main_path}/*convai2*.jsonl')
    all_results = []
    csv_results = []

    csv_results.append(['path',
                        'BLEU',
                        'BERT F1',
                        'BERT-R (recall)',
                        'BERT-P (precision)',
                        'METEOR',
                        'R-L (rougel)',
                        'Average'])
    
    for path in paths:
        json_data = []
        lines = []
        with open(path, 'r') as f:
            for line in f.readlines():
                lines.append(line)
        lines = [line for line in lines if len(line.strip()) > 0]
        for line in lines:
            try:
                json_data.append(json.loads(line))
            except Exception as e:
                print(e)
        configs = json_data[:2]
        results = [line for line in json_data if line.__class__ is dict and 'context' in line.keys()]
        
        preds = [result['pred'] for result in results]
        clean_preds = []
        if DO_PRED_CLEAN:
            for pred in preds:
                search_result = re.search('R:|Q:|Summary:|\n|\:', pred)
                if search_result is not None:
                    clean_preds.append(pred[:search_result.span()[0]])
                else:
                    clean_preds.append(pred)
            preds = clean_preds
        tgts = [result['gt'] for result in results]

        def bleu_score(prediction, ground_truths):
            from sacrebleu.metrics import BLEU
            bleu = BLEU()
            score = bleu.corpus_score(prediction, ground_truths)
            return score

        bleu = bleu_score(preds, [tgts])

        precision, recall, f1 = bertscore.score(preds, tgts, verbose=False, batch_size=64)
        mean_precision = precision.mean().item()
        mean_recall = recall.mean().item()
        mean_f1 = f1.mean().item()

        rouge_results = rouge.compute(predictions=preds, references=tgts)
        rouge1, rouge2, rougel = rouge_results['rouge1'], rouge_results['rouge2'], rouge_results['rougeL']
        me_score = meteor_scorer.compute(predictions=preds, references=tgts)['meteor']

        # Original metrics
        csv_data = [
            path,
            bleu.score,
            mean_f1 * 100.0,
            mean_recall * 100.0,
            mean_precision * 100.0,
            me_score * 100,
            rougel * 100.0,
        ]

        # Calculate the average of the metrics (excluding the path string)
        numeric_metrics = csv_data[1:]  # Exclude the path
        average_score = sum(numeric_metrics) / len(numeric_metrics)

        # Append average to the CSV data
        csv_data.append(average_score)

        # Update result_str to include the average
        result_str = f"""
        path: {path}
        BLEU: {bleu.score}
        BERT F1: {mean_f1 * 100}
        BERT-R (recall): {mean_recall * 100}
        BERT-P (precision): {mean_precision * 100}
        METEOR: {me_score * 100}
        R-L (rougel): {rougel * 100}
        Average: {average_score}
        """

        csv_results.append(csv_data)
        print(result_str)
        all_results.append(result_str)

    with open(results_csv_path, 'w', encoding='utf-8-sig') as file:
        writer = csv.writer(file)
        writer.writerows(csv_results)

if __name__ == '__main__':
    evaluate_folder(_main_path)
