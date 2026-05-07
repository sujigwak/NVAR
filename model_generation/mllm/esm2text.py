import json
import os
import argparse
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from huggingface_hub import hf_hub_download

MAX_RETRY = 100

# 경로 설정
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", ".."))  # _NVAR/
DATA_DIR = os.path.join(ROOT_DIR, "data")
OUTPUT_DIR = os.path.join(ROOT_DIR, "output", "mllm")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


def main(args):

    input_file = args.input_file
    output_file = args.output_dir
    device = args.device

    # 데이터 자동 다운로드
    if not os.path.exists(input_file):
        print("Downloading dataset from HuggingFace...")
        hf_hub_download(
            repo_id="sujigwak/NVAR",
            filename="nvar.jsonl",
            repo_type="dataset",
            local_dir=DATA_DIR
        )

    print(f"Loading ESM2Text model...")
    tokenizer = AutoTokenizer.from_pretrained(
        'habdine/Esm2Text-Base-v1-1',
        trust_remote_code=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        'habdine/Esm2Text-Base-v1-1',
        trust_remote_code=True
    )
    print(f"Model loaded on device: {device}")

    # Load data
    print(f"Reading input file: {input_file}")
    datas = []
    with open(input_file, 'r') as fi:
        for line in fi:
            datas.append(json.loads(line))
    print(f"Total sequences to process: {len(datas)}")

    error_num = 0
    fo = open(output_file, 'w')

    for i, d in tqdm(enumerate(datas, start=1)):
        query = d['variant_sequence']

        retry = MAX_RETRY
        while retry > 0:
            try:
                response = model.generate_protein_description(
                    protein_sequence=query,
                    tokenizer=tokenizer,
                    device=device
                )
                answer = response
                break
            except:
                print('ESM2Text generate error.')
                retry -= 1
        if retry <= 0:
            error_num += 1
            print(f'error_num:{error_num}')
            continue

        d['model_answer'] = answer
        fo.write(json.dumps(d, ensure_ascii=False) + '\n')
        fo.flush()

    fo.close()


def parse_arguments():
    parse = argparse.ArgumentParser(description='Generation setting of esm2text.')
    parse.add_argument('--input_file', type=str,
                       help='The data.jsonl of UniprotKB Variants.',
                       default=os.path.join(DATA_DIR, "nvar.jsonl"))
    parse.add_argument('--output_dir', type=str,
                       help='The path for generation result. It should be a .jsonl file.',
                       default=os.path.join(OUTPUT_DIR, "esm2text_answer.jsonl"))
    parse.add_argument('--device', type=str,
                       help='The type for device. MPS for Mac users.',
                       default='mps')

    return parse.parse_args()


if __name__ == '__main__':
    args = parse_arguments()
    main(args)