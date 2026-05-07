import json
import argparse
from tqdm import tqdm
from transformers import AutoTokenizer, EsmForProteinFolding
import torch
import os
import sys
from huggingface_hub import hf_hub_download

# Add Prot2Text to path
PROT2TEXT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "Prot2Text"))  # _NVAR/Prot2Text/
sys.path.insert(0, PROT2TEXT_ROOT)
from prot2text_model.Model import Prot2TextModel
from prot2text_model.tokenization_prot2text import Prot2TextTokenizer

MAX_RETRY = 100

# 경로 설정
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", ".."))  # _NVAR/
DATA_DIR = os.path.join(ROOT_DIR, "data")
OUTPUT_DIR = os.path.join(ROOT_DIR, "output", "mllm")
CACHE_DIR = os.path.join(ROOT_DIR, "cache", "pdb_files")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

def resolve_device(device):
    if device:
        if device == "cuda" and not torch.cuda.is_available():
            print("CUDA not available; falling back to CPU")
            return "cpu"
        if device == "mps" and not torch.backends.mps.is_available():
            print("MPS not available; falling back to CPU")
            return "cpu"
        return device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_model_path(model_path):
    if model_path.startswith(".") or model_path.startswith("/"):
        model_path = os.path.abspath(model_path)
        if not os.path.isdir(model_path):
            raise FileNotFoundError(f"Model directory not found: {model_path}")
    return model_path


def resolve_sequence_key(sample):
    for key in ("variated_sequence", "varited_sequence", "variant_sequence"):
        if key in sample:
            return key
    raise KeyError("No sequence key found. Expected one of: variated_sequence, varited_sequence, variant_sequence")


def load_data(input_file):
    datas = []
    with open(input_file, 'r') as fi:
        for line in fi:
            datas.append(json.loads(line))
    return datas


def resolve_target_indices(total_count, sequence_index=None, start_index=None, end_index=None):
    if sequence_index is not None:
        if sequence_index < 1 or sequence_index > total_count:
            raise ValueError(f"sequence_index out of range: {sequence_index} (1..{total_count})")
        return [sequence_index]

    start_index = 1 if start_index is None else start_index
    end_index = total_count if end_index is None else end_index
    if start_index < 1 or end_index > total_count or start_index > end_index:
        raise ValueError(
            f"Invalid index range: start_index={start_index}, end_index={end_index}, total={total_count}"
        )
    return list(range(start_index, end_index + 1))


def main(args):

    input_file = args.input_file
    output_dir = args.output_dir
    device = resolve_device(args.device)
    pdb_cache_dir = args.pdb_cache_dir
    model_path = resolve_model_path(args.model_path)

    # 데이터 자동 다운로드
    if not os.path.exists(input_file):
        print("Downloading dataset from HuggingFace...")
        hf_hub_download(
            repo_id="sujigwak/NVAR",
            filename="nvar.jsonl",
            repo_type="dataset",
            local_dir=DATA_DIR
        )

    # Create PDB cache and output directories
    os.makedirs(pdb_cache_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(output_dir)), exist_ok=True)

    # Load Prot2Text model
    print(f"Loading Prot2Text model from: {model_path}")
    tokenizer = Prot2TextTokenizer.from_pretrained(model_path)
    model = Prot2TextModel.from_pretrained(model_path)
    model = model.to(device)
    print(f"Prot2Text model loaded on device: {device}")

    # Load data
    datas = load_data(input_file)
    print(f"Total sequences to process: {len(datas)}")

    if not datas:
        raise ValueError("Input data is empty.")
    sequence_key = resolve_sequence_key(datas[0])

    if args.all_cached_pdb:
        import re as _re
        pdb_files = sorted(
            f for f in os.listdir(pdb_cache_dir) if _re.match(r'^seq_(\d+)\.pdb$', f)
        )
        if not pdb_files:
            raise FileNotFoundError(f"No seq_N.pdb files found in: {pdb_cache_dir}")
        target_indices = sorted(
            int(_re.match(r'^seq_(\d+)\.pdb$', f).group(1)) for f in pdb_files
        )
        args.use_cached_pdb = True
        print(f"Found {len(target_indices)} cached PDB files in: {pdb_cache_dir}")
    else:
        target_indices = resolve_target_indices(
            len(datas),
            sequence_index=args.sequence_index,
            start_index=args.start_index,
            end_index=args.end_index,
        )
    print(f"Target sequence indices: {target_indices}")

    esmfold_tokenizer = None
    esmfold_model = None
    if not args.use_cached_pdb:
        print("Loading ESMFold model for structure prediction...")
        esmfold_tokenizer = AutoTokenizer.from_pretrained("facebook/esmfold_v1")
        esmfold_model = EsmForProteinFolding.from_pretrained("facebook/esmfold_v1", low_cpu_mem_usage=True)
        esmfold_model = esmfold_model.to(device)
        esmfold_model.eval()
        print("ESMFold model loaded")

    error_num = 0
    with open(output_dir, 'w', encoding='utf-8') as fo:
        target_data = [(i, datas[i - 1]) for i in target_indices]
        for i, d in tqdm(target_data, total=len(target_data)):
            query = d[sequence_key]

            pdb_filename = f"seq_{i}.pdb"
            protein_pdb_path = os.path.join(pdb_cache_dir, pdb_filename)

            print(f"\n[{i}/{len(datas)}] Testing sequence (length: {len(query)})")

            if args.use_cached_pdb:
                if not os.path.isfile(protein_pdb_path):
                    print(f"  Cached PDB not found: {protein_pdb_path}")
                    error_num += 1
                    continue
                print(f"  Using cached PDB: {protein_pdb_path}")
            else:
                try:
                    inputs = esmfold_tokenizer([query], return_tensors="pt", add_special_tokens=False)
                    inputs = {k: v.to(device) for k, v in inputs.items()}

                    with torch.no_grad():
                        outputs = esmfold_model(**inputs)

                    pdb_string = esmfold_model.output_to_pdb(outputs)[0]

                    with open(protein_pdb_path, 'w', encoding='utf-8') as f:
                        f.write(pdb_string)

                    print(f"  PDB saved: {protein_pdb_path}")
                except Exception as e:
                    print(f"  Error generating PDB: {e}")
                    error_num += 1
                    continue

            retry = args.max_retry
            while retry > 0:
                try:
                    response = model.generate_protein_description(
                        protein_pdb_path=protein_pdb_path,
                        protein_sequence=query,
                        tokenizer=tokenizer,
                        device=device,
                        debug_graph_exception=args.debug_graph_exception,
                        keep_graph_artifacts=args.keep_graph_artifacts,
                    )
                    answer = response[0] if isinstance(response, list) else response
                    break
                except Exception as e:
                    print(f'  Prot2Text generate error: {e}')
                    retry -= 1

            if retry <= 0:
                error_num += 1
                print(f'  Error count: {error_num}')
                continue

            d['model_answer'] = answer
            fo.write(json.dumps(d, ensure_ascii=False) + '\n')
            fo.flush()

    print(f"Done. total errors: {error_num}")


def parse_arguments():
    parse = argparse.ArgumentParser(description='Generation setting of prot2text.')
    parse.add_argument('--input_file', type=str,
                       help='The data.jsonl of UniprotKB Variants.',
                       default=os.path.join(DATA_DIR, "nvar.jsonl"))
    parse.add_argument('--output_dir', type=str,
                       help='The path for generation result. It should be a .jsonl file.',
                       default=os.path.join(OUTPUT_DIR, "prot2text_answer.jsonl"))
    parse.add_argument('--device', type=str,
                       help='The type for device. cuda/cpu/mps.',
                       default=None)
    parse.add_argument('--pdb_cache_dir', type=str,
                       help='Directory to cache generated PDB files.',
                       default=CACHE_DIR)
    parse.add_argument('--model_path', type=str,
                       help='Prot2Text model path (local directory or HF repo id).',
                       default='habdine/Prot2Text-Large-v1-1')
    parse.add_argument('--sequence_index', type=int,
                       help='1-based index of the single sequence to test.',
                       default=None)
    parse.add_argument('--all_cached_pdb', action='store_true',
                       help='Run inference on all seq_N.pdb files found in pdb_cache_dir.')
    parse.add_argument('--start_index', type=int,
                       help='1-based start index for a range test.',
                       default=None)
    parse.add_argument('--end_index', type=int,
                       help='1-based end index for a range test.',
                       default=None)
    parse.add_argument('--use_cached_pdb', action='store_true',
                       help='Reuse an existing cached PDB instead of generating a new one.')
    parse.add_argument('--debug_graph_exception', action='store_true',
                       help='Show the original exception and traceback from graph construction.')
    parse.add_argument('--keep_graph_artifacts', action='store_true',
                       help='Keep intermediate graph tensors under ./.tmp/pdb for inspection.')
    parse.add_argument('--max_retry', type=int,
                       help='Maximum retries for Prot2Text generation.',
                       default=1)

    return parse.parse_args()


if __name__ == '__main__':
    args = parse_arguments()
    main(args)