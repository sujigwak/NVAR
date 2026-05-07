import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import json
import os
import numpy as np
import matplotlib.pyplot as plt
from rouge_score import rouge_scorer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from huggingface_hub import hf_hub_download

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# 경로 설정
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", ".."))  # _NVAR/
DATA_DIR = os.path.join(ROOT_DIR, "data")
OUTPUT_DIR = os.path.join(ROOT_DIR, "output", "mllm")
OFFLOAD_DIR = os.path.join(ROOT_DIR, "cache", "offload")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(OFFLOAD_DIR, exist_ok=True)

# 데이터 로드
reference_data_path = os.path.join(DATA_DIR, "nvar.jsonl")

if not os.path.exists(reference_data_path):
    print("Downloading dataset from HuggingFace...")
    hf_hub_download(
        repo_id="sujigwak/NVAR",
        filename="nvar.jsonl",
        repo_type="dataset",
        local_dir=DATA_DIR
    )

df = pd.read_json(reference_data_path, lines=True)

# reference_text 생성 (effect가 loss인 행에만 적용)
def make_reference_text(row):
    if row['effect'] == 'loss':
        return f"{row['reference_function']} But, loss of {row['target']} occurs."
    return None

df['reference_text'] = df.apply(make_reference_text, axis=1)

df2 = df[df['reference_text'].notnull()]
print(len(df2))

# 인퍼런스 코드
model = AutoModelForCausalLM.from_pretrained(
    pretrained_model_name_or_path="xiao-fei/Prot2Text-V2-11B-Instruct-hf",
    trust_remote_code=True,
    torch_dtype=torch.bfloat16,
    # quantization_config=bnb_config,
    # load_in_8bit=True,
    device_map="cuda",
    offload_folder=OFFLOAD_DIR
)
esm_tokenizer = AutoTokenizer.from_pretrained("facebook/esm2_t36_3B_UR50D")
llama_tokenizer = AutoTokenizer.from_pretrained(
    pretrained_model_name_or_path="meta-llama/Llama-3.1-8B-Instruct",
    pad_token='<|reserved_special_token_0|>'
)

system_message = (
    "You are a scientific assistant specialized in protein function "
    "predictions. Given the sequence embeddings and other information "
    "of a protein, describe its function clearly and concisely in "
    "professional language. "
)
placeholder = '<|reserved_special_token_1|>'

output_path = os.path.join(OUTPUT_DIR, "prot2text_v2_answer.jsonl")

with open(output_path, "w", encoding="utf-8") as fout:
    for idx, row in df2.iterrows():
        sequence = row["variated_sequence"] if "variated_sequence" in row else ""
        user_message = "Sequence embeddings: " + placeholder * (len(sequence)+2)
        tokenized_prompt = llama_tokenizer.apply_chat_template(
            [
                {"role": "system", "content": system_message},
                {"role": "user", "content": user_message}
            ],
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
            return_dict=True
        )
        tokenized_sequence = esm_tokenizer(
            sequence,
            return_tensors="pt"
        )
        model.eval()
        with torch.no_grad():
            generated = model.generate(
                inputs=tokenized_prompt["input_ids"].to(model.device),
                attention_mask=tokenized_prompt["attention_mask"].to(model.device),
                protein_input_ids=tokenized_sequence["input_ids"].to(model.device),
                protein_attention_mask=tokenized_sequence["attention_mask"].to(model.device),
                max_new_tokens=256,
                eos_token_id=128009,
                pad_token_id=128002,
                return_dict_in_generate=False,
                num_beams=1,
                do_sample=False,
            )
        model_answer = llama_tokenizer.decode(generated[0], skip_special_tokens=True)
        result = {
            "model_answer": model_answer,
            "reference_function": row.get("reference_function", ""),
            "reference_text": row.get("reference_text", ""),
            "lost_function": row.get("target", ""),
            "variated_sequence": sequence
        }
        fout.write(json.dumps(result, ensure_ascii=False) + "\n")
        if idx % 10 == 0:
            print(f"{idx+1}/{len(df)} rows processed")

        del generated, tokenized_prompt, tokenized_sequence
        torch.cuda.empty_cache()

print(f"Inference results saved to {output_path}")

# 인퍼런스 결과 로드
model_output_path = os.path.join(OUTPUT_DIR, "prot2text_v2_answer.jsonl")
df3 = pd.read_json(model_output_path, lines=True)
l = len(df3)

df4 = pd.DataFrame({
    'lost_function': df2['target'][:l].values,
    'reference_text': df2['reference_text'][:l].values,
    'model_answer': df3['model_answer'].values,
    'reference_function': df2['reference_function'][:l].values
})

df5 = df4[df4['reference_text'].notnull()]

def add_prefix_to_lost_function(df, prefix):
    return df['lost_function'].apply(lambda x: f"{prefix} {x}" if pd.notnull(x) else "")

merged = df5.copy()
merged['reference_function'] = merged['reference_function'].astype(str).fillna("")
merged['reference_text'] = merged['reference_text'].astype(str).fillna("")
merged['model_answer'] = merged['model_answer'].astype(str).fillna("")
merged['loss_of_reference'] = add_prefix_to_lost_function(merged, 'loss of')
merged['gain_of_reference'] = add_prefix_to_lost_function(merged, 'gain of')

smooth = SmoothingFunction().method1
rouge = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)

bleu2_scores = [sentence_bleu([ref.split()], pred.split(), weights=(0.5, 0.5), smoothing_function=smooth) for ref, pred in zip(merged['reference_text'], merged['model_answer'])]
bleu4_scores = [sentence_bleu([ref.split()], pred.split(), weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smooth) for ref, pred in zip(merged['reference_text'], merged['model_answer'])]
rouge1, rouge2, rougel = [], [], []
for ref, pred in zip(merged['reference_text'], merged['model_answer']):
    scores = rouge.score(ref, pred)
    rouge1.append(scores['rouge1'].fmeasure)
    rouge2.append(scores['rouge2'].fmeasure)
    rougel.append(scores['rougeL'].fmeasure)

bleu2_scores_loss = [sentence_bleu([ref.split()], pred.split(), weights=(0.5, 0.5), smoothing_function=smooth) for ref, pred in zip(merged['loss_of_reference'], merged['model_answer'])]
bleu4_scores_loss = [sentence_bleu([ref.split()], pred.split(), weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smooth) for ref, pred in zip(merged['loss_of_reference'], merged['model_answer'])]
rouge1_loss, rouge2_loss, rougel_loss = [], [], []
for ref, pred in zip(merged['loss_of_reference'], merged['model_answer']):
    scores = rouge.score(ref, pred)
    rouge1_loss.append(scores['rouge1'].fmeasure)
    rouge2_loss.append(scores['rouge2'].fmeasure)
    rougel_loss.append(scores['rougeL'].fmeasure)

bleu2_scores_gain = [sentence_bleu([ref.split()], pred.split(), weights=(0.5, 0.5), smoothing_function=smooth) for ref, pred in zip(merged['gain_of_reference'], merged['model_answer'])]
bleu4_scores_gain = [sentence_bleu([ref.split()], pred.split(), weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smooth) for ref, pred in zip(merged['gain_of_reference'], merged['model_answer'])]
rouge1_gain, rouge2_gain, rougel_gain = [], [], []
for ref, pred in zip(merged['gain_of_reference'], merged['model_answer']):
    scores = rouge.score(ref, pred)
    rouge1_gain.append(scores['rouge1'].fmeasure)
    rouge2_gain.append(scores['rouge2'].fmeasure)
    rougel_gain.append(scores['rougeL'].fmeasure)

bleu2_scores_original = [sentence_bleu([ref.split()], pred.split(), weights=(0.5, 0.5), smoothing_function=smooth) for ref, pred in zip(merged['reference_function'], merged['model_answer'])]
bleu4_scores_original = [sentence_bleu([ref.split()], pred.split(), weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smooth) for ref, pred in zip(merged['reference_function'], merged['model_answer'])]
rouge1_original, rouge2_original, rougel_original = [], [], []
for ref, pred in zip(merged['reference_function'], merged['model_answer']):
    scores = rouge.score(ref, pred)
    rouge1_original.append(scores['rouge1'].fmeasure)
    rouge2_original.append(scores['rouge2'].fmeasure)
    rougel_original.append(scores['rougeL'].fmeasure)

def exact_match_score(refs, preds):
    return [int(str(ref).strip() == str(pred).strip()) for ref, pred in zip(refs, preds)]

metric_names = ['Exact Match', 'BLEU-2', 'BLEU-4', 'ROUGE-1', 'ROUGE-2', 'ROUGE-L']

exact_match_reference = np.mean(exact_match_score(merged['reference_text'], merged['model_answer']))
exact_match_original = np.mean(exact_match_score(merged['reference_function'], merged['model_answer']))
exact_match_loss = np.mean(exact_match_score(merged['loss_of_reference'], merged['model_answer']))
exact_match_gain = np.mean(exact_match_score(merged['gain_of_reference'], merged['model_answer']))

reference_means = [exact_match_reference, np.mean(bleu2_scores), np.mean(bleu4_scores), np.mean(rouge1), np.mean(rouge2), np.mean(rougel)]
original_means = [exact_match_original, np.mean(bleu2_scores_original), np.mean(bleu4_scores_original), np.mean(rouge1_original), np.mean(rouge2_original), np.mean(rougel_original)]
loss_of_means = [exact_match_loss, np.mean(bleu2_scores_loss), np.mean(bleu4_scores_loss), np.mean(rouge1_loss), np.mean(rouge2_loss), np.mean(rougel_loss)]
gain_of_means = [exact_match_gain, np.mean(bleu2_scores_gain), np.mean(bleu4_scores_gain), np.mean(rouge1_gain), np.mean(rouge2_gain), np.mean(rougel_gain)]

# 0~1 -> 0~100
reference_means = [v * 100 for v in reference_means]
original_means = [v * 100 for v in original_means]
loss_of_means = [v * 100 for v in loss_of_means]
gain_of_means = [v * 100 for v in gain_of_means]

x = np.arange(len(metric_names))
width = 0.18
colors = ["#6FA8DC", "#7BC8A4", "#E78B84", "#B39DDB"]

plt.figure(figsize=(13, 6), dpi=300)
bars1 = plt.bar(x - 1.5*width, original_means, width, label='reference function', color=colors[0], edgecolor='black', linewidth=0.6)
bars2 = plt.bar(x - 0.5*width, reference_means, width, label='new label', color=colors[1], edgecolor='black', linewidth=0.6)
bars3 = plt.bar(x + 0.5*width, loss_of_means, width, label='loss of {lost function}', color=colors[2], edgecolor='black', linewidth=0.6)
bars4 = plt.bar(x + 1.5*width, gain_of_means, width, label='gain of {lost function}', color=colors[3], edgecolor='black', linewidth=0.6)

plt.xticks(x, metric_names, fontsize=14)
plt.ylabel('Mean Score (%)', fontsize=14)
plt.ylim(0, 100)
plt.yticks(range(0, 101, 20))
plt.title('Performance Measures across Natural Variants (Prot2Text-V2)', fontsize=13)
plt.legend(fontsize=11, frameon=False)
plt.tight_layout()

def annotate_bars(bars):
    for bar in bars:
        height = bar.get_height()
        plt.annotate(f'{height:.1f}',
                     xy=(bar.get_x() + bar.get_width() / 2, height),
                     xytext=(0, 3),
                     textcoords="offset points",
                     ha='center', va='bottom', fontsize=9)

for bars in [bars1, bars2, bars3, bars4]:
    annotate_bars(bars)

plot_path = os.path.join(OUTPUT_DIR, "prot2text_v2_eval_plot.png")
plt.savefig(plot_path, dpi=300, bbox_inches="tight")
print(f"Plot saved to {plot_path}")

def print_scores_and_example(label, refs, preds, bleu2, bleu4, r1, r2, rl, idx=0):
    exact_matches = [int(str(ref).strip() == str(pred).strip()) for ref, pred in zip(refs, preds)]
    print(f"\n==== {label} ====")
    print(f"Exact Match 평균: {np.mean(exact_matches):.4f}")
    print(f"BLEU-2 평균: {np.mean(bleu2):.4f}")
    print(f"BLEU-4 평균: {np.mean(bleu4):.4f}")
    print(f"ROUGE-1 평균: {np.mean(r1):.4f}")
    print(f"ROUGE-2 평균: {np.mean(r2):.4f}")
    print(f"ROUGE-L 평균: {np.mean(rl):.4f}")
    print(f"예시 (index={idx}):")
    print(f"  Reference: {list(refs)[idx]}")
    print(f"  Prediction: {list(preds)[idx]}")

first_idx = 0
print_scores_and_example("reference_text", merged['reference_text'], merged['model_answer'], bleu2_scores, bleu4_scores, rouge1, rouge2, rougel, first_idx)
print_scores_and_example("loss_of_reference", merged['loss_of_reference'], merged['model_answer'], bleu2_scores_loss, bleu4_scores_loss, rouge1_loss, rouge2_loss, rougel_loss, first_idx)
print_scores_and_example("gain_of_reference", merged['gain_of_reference'], merged['model_answer'], bleu2_scores_gain, bleu4_scores_gain, rouge1_gain, rouge2_gain, rougel_gain, first_idx)
print_scores_and_example("reference_function", merged['reference_function'], merged['model_answer'], bleu2_scores_original, bleu4_scores_original, rouge1_original, rouge2_original, rougel_original, first_idx)