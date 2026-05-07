import pandas as pd
import json, re, csv, os
from huggingface_hub import hf_hub_download

# 경로 설정
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "..", "..", ".."))
DATA_DIR = os.path.join(ROOT_DIR, "data")
OUTPUT_DIR = os.path.join(ROOT_DIR, "output", "llm")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 1. 데이터 로드
data_path = os.path.join(DATA_DIR, "nvar.jsonl")

if not os.path.exists(data_path):
    print("Downloading dataset from HuggingFace...")
    hf_hub_download(
        repo_id="sujigwak/NVAR",
        filename="nvar.jsonl",
        repo_type="dataset",
        local_dir=DATA_DIR
    )

df = pd.read_json(data_path, lines=True)


# 2. 데이터 필터링
df2 = df[df['effect'] != ""]


# 3. target 컬럼의 빈도수 확인 (상위 5개)
neutral = df2[df2['effect'] == 'neutral']
loss = df2[(df2['effect'] == 'loss') & (df2['target'] != "")]
gain = df2[(df2['effect'] == 'gain') & (df2['target'] != "")]
loss_top_5_entities = loss['target'].value_counts().head(5)
gain_top_5_entities = gain['target'].value_counts().head(5)

print("--- 상위 5개 Entity 빈도수 ---")
print(loss_top_5_entities, "\n")
print("--- 상위 5개 Entity 빈도수 ---")
print(gain_top_5_entities, "\n")

top_entities = list(loss_top_5_entities.index) + list(gain_top_5_entities.index)
df3 = df2[df2['target'].isin(top_entities)].copy()

print(f"필터링된 데이터(df3) 개수: {len(df3)}", "\n")
print(df3['target'].value_counts(), "\n")


# -3. 카테고리 정의 및 매핑 함수
categories = [
    "activity", "enzyme_activity", "transport",
    "receptor_activity", "channel_function", "dna_binding"
]


def map_target_to_category(target_str):
    t = str(target_str).lower()
    if 'enzyme' in t: return 'enzyme_activity'
    if 'dna' in t or 'transcription' in t: return 'dna_binding'
    if 'transport' in t or 'carnitine' in t: return 'transport'
    if 'receptor' in t: return 'receptor_activity'
    if 'channel' in t: return 'channel_function'
    return 'activity'


def build_prompt_mapped(row):
    return f"""
You are an expert in protein biology.

Reference sequence:
{row['reference_sequence']}

Variant:
Reference residue:
{row['reference_residue']}
Position start:
{row['position_start']}
Position end:
{row['position_end']}
Variant redsidue:
{row['variant_residue']}

Task:
1. Describe the original function of the protein.
2. Analyze how the variant may affect the protein.
3. Determine the effect of the variant by choosing ONE:
   - loss
   - gain
   - neutral
4. Identify the affected functional target by choosing ONE from:
   - activity
   - enzyme_activity
   - transport
   - receptor_activity
   - channel_function
   - dna_binding

Output format (JSON only):
{{
    "effect": "<loss | gain | neutral>",
    "target": "<activity | enzyme_activity | transport | receptor_activity | channel_function | dna_binding>"
}}

Return ONLY valid JSON.
Your thinking process must be brief and focused. Immediately output the JSON after concluding your thought.
"""

# -4. df3에 매핑된 정답 추가
df3['mapped_target'] = df3['target'].apply(map_target_to_category)


def get_model_prediction(prompt, tokenizer, model):
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True
    )
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
    generated_ids = model.generate(
        **model_inputs,
        temperature=0.1,
        max_new_tokens=2048
    )
    output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()
    content = tokenizer.decode(output_ids, skip_special_tokens=True).strip("\n")
    return content


from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "Qwen/Qwen3-1.7B"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype="auto",
    device_map="auto"
)

for idx, row in df3.iterrows():
    prompt = build_prompt_mapped(row)
    prediction = get_model_prediction(prompt, tokenizer, model)
    print(f"정답: {row['effect'], row['mapped_target']}, 예측: {prediction}")
    break


from sklearn.metrics import accuracy_score, f1_score

# 초기화
y_true_effect, y_pred_effect = [], []
y_true_target, y_pred_target = [], []

model_short_name = model_name.replace("/", "_")
output_file = os.path.join(OUTPUT_DIR, f"results_{model_short_name}_abl.csv")
error_log_path = os.path.join(OUTPUT_DIR, f"error_log_{model_short_name}_abl.txt")
processed_indices = set()

if os.path.exists(output_file):
    df_existing = pd.read_csv(output_file)
    processed_indices = set(df_existing['idx'].unique())

if not os.path.exists(output_file):
    with open(output_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['idx', 'gold_effect', 'gold_target_mapped', 'pred_effect', 'pred_target'])

for idx, row in df3.iterrows():
    if idx in processed_indices:
        continue

    prompt = build_prompt_mapped(row)
    prediction_raw = get_model_prediction(prompt, tokenizer, model)

    gold_effect = str(row['effect']).strip().lower()
    gold_target = str(row['mapped_target']).strip().lower()

    try:
        json_match = re.search(r'\{.*\}', prediction_raw, re.DOTALL)
        if json_match:
            pred_data = json.loads(json_match.group(0))
            p_effect = str(pred_data.get("effect", "")).strip().lower()
            p_target = str(pred_data.get("target", "")).strip().lower()
        else:
            p_effect, p_target = "parse_error", "parse_error"
            with open(error_log_path, "a", encoding='utf-8') as f:
                f.write(f"ID: {idx} | Error: no JSON found\nRaw: {prediction_raw}\n{'-'*50}\n")

    except Exception as e:
        p_effect, p_target = "parse_error", "parse_error"
        with open(error_log_path, "a", encoding='utf-8') as f:
            f.write(f"[[INDEX: {idx}]]\n")
            f.write(f"REASON: {str(e)}\n")
            f.write(f"RAW_CONTENT:\n{prediction_raw}\n")
            f.write(f"{'='*50}\n")

    y_true_effect.append(gold_effect)
    y_pred_effect.append(p_effect)
    y_true_target.append(gold_target)
    y_pred_target.append(p_target)

    with open(output_file, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([idx, gold_effect, gold_target, p_effect, p_target])


# --- 평가 및 출력 ---
def print_metrics(y_true, y_pred, label_name):
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='macro')
    print(f"[{label_name}] Accuracy: {acc:.4f} | Macro F1: {f1:.4f}")

print_metrics(y_true_effect, y_pred_effect, "Effect")
print_metrics(y_true_target, y_pred_target, "Target")