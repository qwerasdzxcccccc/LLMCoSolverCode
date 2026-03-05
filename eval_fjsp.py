#!/usr/bin/env python3
"""
FJSP evaluation script following the pattern of eval.py
"""
import argparse
import torch
import json
import re
import ast
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from tqdm import tqdm


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Evaluator for FJSP (Flexible Job Shop Scheduling Problem)')

    # Model and data parameters
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to the trained model checkpoint')
    parser.add_argument('--test_file', type=str, default='./data/fjsp/fjsp_test.json',
                        help='Path to test data file')

    # Evaluation method selection
    parser.add_argument('--eval_method', type=str, default='vanilla', choices=['vanilla', 'best_of_n'],
                        help='Evaluation method: vanilla or best_of_n')

    # Parameters for both methods
    parser.add_argument('--num_samples', type=int, default=100,
                        help='Number of samples to evaluate (default: 100)')

    # Parameters specific to Best-of-N evaluation
    parser.add_argument('--batch_size', type=int, default=1, help='Batch size for evaluation (best_of_n only)')
    parser.add_argument('--best_of_n', type=int, default=8, help='Number of solutions to generate per prompt (best_of_n only)')
    parser.add_argument('--temperature', type=float, default=0.7, help='Sampling temperature')
    parser.add_argument('--top_p', type=float, default=0.9, help='Nucleus sampling parameter (best_of_n only)')

    # Generation parameters
    parser.add_argument('--max_new_tokens', type=int, default=30000,
                        help='Maximum tokens to generate')

    args = parser.parse_args()
    return args


def load_model_and_tokenizer(model_path):
    """
    Load the model and tokenizer from the given path.

    Args:
        model_path (str): Path to the model

    Returns:
        tuple: (model, tokenizer, pipeline)
    """
    print(f"Loading model from: {model_path}")

    # Try to use unsloth if available, otherwise use transformers
    try:
        from unsloth import FastLanguageModel
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_path,
            max_seq_length=20000,
            dtype=None,
            load_in_4bit=False,
        )
        FastLanguageModel.for_inference(model)
        pipe = pipeline("text-generation", model=model, tokenizer=tokenizer)
        print("Model loaded using Unsloth")
    except ImportError:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map="auto",
            torch_dtype=torch.float16
        )
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        pipe = pipeline("text-generation", model=model, tokenizer=tokenizer)
        print("Model loaded using Transformers")

    return model, tokenizer, pipe


def load_test_dataset(test_file):
    """
    Load the test dataset.

    Args:
        test_file (str): Path to test data file

    Returns:
        list: Test dataset
    """
    print(f"Loading test data from: {test_file}")
    with open(test_file, 'r', encoding='utf-8') as f:
        test_data = json.load(f)
    print(f"Test dataset size: {len(test_data)}")
    return test_data


def get_generation_kwargs(tokenizer, eval_method, n=8, temperature=0.7, top_p=0.9, max_new_tokens=30000):
    """
    Prepare generation kwargs based on the evaluation method.

    Args:
        tokenizer: The tokenizer for the model
        eval_method (str): Evaluation method ('vanilla' or 'best_of_n')
        n (int): Number of solutions to generate per prompt (for best_of_n)
        temperature (float): Sampling temperature
        top_p (float): Nucleus sampling parameter (for best_of_n)
        max_new_tokens (int): Maximum tokens to generate

    Returns:
        dict: Generation kwargs
    """
    if eval_method == 'vanilla':
        return {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "temperature": 0.1,
            "eos_token_id": tokenizer.eos_token_id,
            "pad_token_id": tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        }
    else:  # best_of_n
        return {
            "max_new_tokens": max_new_tokens,
            "do_sample": True,
            "temperature": temperature,
            "top_p": top_p,
            "num_return_sequences": n,
            "eos_token_id": tokenizer.eos_token_id,
            "pad_token_id": tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        }


def prepare_prompt(eval_dataset, idx):
    """
    Prepare a prompt for the model.

    Args:
        eval_dataset: The evaluation dataset
        idx (int): Index of the sample

    Returns:
        str: Formatted prompt
    """
    alpaca_prompt = """Below is an instruction describing a combinatorial optimization problem. It is paired with an input that provides the data of the instance.
    Your task is to produce a feasible solution that optimizes (minimizes or maximizes) the given objective.

    ### Instruction:{}

    ### Input:{}

    ### Response:"""

    instruction = eval_dataset[idx]['instruction']
    user_input = eval_dataset[idx]['input']
    prompt = alpaca_prompt.format(instruction, user_input)
    return prompt


def extract_json_from_text(text):
    """
    Extract valid JSON from text using multiple strategies.

    Args:
        text (str): Text containing JSON

    Returns:
        dict or None: Parsed JSON or None if extraction fails
    """
    # Strategy 1: Try to find complete JSON object
    json_match = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', text, re.DOTALL)
    if json_match:
        try:
            json_str = json_match.group(0)
            json_str = fix_common_json_issues(json_str)
            return json.loads(json_str)
        except:
            pass

    # Strategy 2: Find text after ### Response:
    response_match = re.search(r'### Response:\s*(.*)', text, re.DOTALL)
    if response_match:
        response_text = response_match.group(1).strip()
        try:
            json_str = fix_common_json_issues(response_text)
            return json.loads(json_str)
        except:
            pass

    return None


def fix_common_json_issues(json_str):
    """
    Fix common JSON formatting issues.

    Args:
        json_str (str): JSON string with potential issues

    Returns:
        str: Fixed JSON string
    """
    # Remove trailing commas
    json_str = re.sub(r',\s*([}\]])', r'\1', json_str)

    # Fix single quotes to double quotes
    json_str = json_str.replace("'", '"')

    return json_str


def parse_problem_instance(input_text):
    """
    Parse FJSP problem instance from input text to extract processing_times and ops_per_job.

    Args:
        input_text (str): Input text containing problem description

    Returns:
        tuple: (processing_times, ops_per_job) or (None, None) if parsing fails
    """
    processing_times = {}
    ops_per_job = {}

    try:
        # Try machine-based grouping first
        # Pattern: "Machine X can process:\n  Job Y Operation Z duration W mins."
        machine_pattern = r'Machine (\d+) can process:'
        if re.search(machine_pattern, input_text):
            machines = re.findall(machine_pattern, input_text)
            for machine_idx, machine_match in enumerate(re.finditer(machine_pattern, input_text)):
                machine_id = int(machine_match.group(1))
                # Find all operations for this machine
                machine_section_start = machine_match.end()
                next_machine = re.search(machine_pattern, input_text[machine_section_start:])
                if next_machine:
                    machine_section = input_text[machine_section_start:machine_section_start + next_machine.start()]
                else:
                    machine_section = input_text[machine_section_start:]

                # Parse operations: "Job Y Operation Z duration W mins."
                op_pattern = r'Job (\d+) Operation (\d+) duration (\d+) mins'
                for op_match in re.finditer(op_pattern, machine_section):
                    job = int(op_match.group(1))
                    op = int(op_match.group(2))
                    duration = int(op_match.group(3))

                    if (job, op) not in processing_times:
                        processing_times[(job, op)] = {}
                    processing_times[(job, op)][machine_id] = duration

                    if job not in ops_per_job:
                        ops_per_job[job] = 0
                    ops_per_job[job] = max(ops_per_job[job], op + 1)

        # Try job-based grouping
        if not processing_times:
            # Pattern: "Job X:\n  Operation Y can be done on: Machine Z (W mins), ..."
            job_pattern = r'Job (\d+):'
            for job_match in re.finditer(job_pattern, input_text):
                job = int(job_match.group(1))
                job_section_start = job_match.end()
                next_job = re.search(job_pattern, input_text[job_section_start:])
                if next_job:
                    job_section = input_text[job_section_start:job_section_start + next_job.start()]
                else:
                    job_section = input_text[job_section_start:]

                # Parse operations: "Operation Y can be done on: Machine Z (W mins), ..."
                op_pattern = r'Operation (\d+) can be done on:(.*?)(?=\n\s*Operation|$)'
                for op_match in re.finditer(op_pattern, job_section, re.DOTALL):
                    op = int(op_match.group(1))
                    machines_text = op_match.group(2)

                    # Parse machine durations: "Machine Z (W mins)"
                    machine_pattern = r'Machine (\d+) \((\d+) mins\)'
                    for m_match in re.finditer(machine_pattern, machines_text):
                        machine = int(m_match.group(1))
                        duration = int(m_match.group(2))

                        if (job, op) not in processing_times:
                            processing_times[(job, op)] = {}
                        processing_times[(job, op)][machine] = duration

                    if job not in ops_per_job:
                        ops_per_job[job] = 0
                    ops_per_job[job] = max(ops_per_job[job], op + 1)

        if processing_times and ops_per_job:
            return processing_times, ops_per_job
        else:
            return None, None

    except Exception as e:
        print(f"Error parsing problem instance: {e}")
        return None, None


def compute_makespan_safe(schedule_dict):
    """
    Compute the makespan for a given schedule dictionary safely.

    Args:
        schedule_dict (dict): Schedule dictionary with job operations

    Returns:
        float: Makespan or infinity if invalid
    """
    try:
        max_end_time = 0
        for job_id, operations in schedule_dict.items():
            for op in operations:
                if op['end'] > max_end_time:
                    max_end_time = op['end']
        return max_end_time
    except Exception as e:
        return float('inf')


def check_fjsp_feasibility(
    schedule,
    processing_times,
    ops_per_job
):
    """
    Check if a FJSP schedule satisfies all hard constraints:
    1. Time validity (start >= 0, end > start)
    2. Operation uniqueness (no duplicate operations)
    3. Machine eligibility (each operation assigned to an eligible machine)
    4. Processing time correctness (end - start equals expected processing time)
    5. Completeness (all operations are scheduled)
    6. Precedence constraints (operations in a job follow order)
    7. Machine capacity (no overlapping tasks on same machine)

    Args:
        schedule (list): List of task dicts with keys: job, op, machine, start, end
        processing_times (dict): Dict mapping (job, op) -> {machine: duration}
        ops_per_job (dict): Dict mapping job -> number of operations

    Returns:
        tuple: (feasible (bool), reason (str))
    """

    # ---------- 基础结构 ----------
    seen_ops = set()
    job_ops = {}          # job -> list of (op, start, end)
    machine_tasks = {}    # machine -> list of (start, end, job, op)

    for task in schedule:
        job = task["job"]
        op = task["op"]
        m = task["machine"]
        s = task["start"]
        e = task["end"]

        # ---------- 时间合法 ----------
        if s < 0 or e <= s:
            return False, f"Invalid time interval: job {job} op {op}"

        # ---------- operation 唯一 ----------
        if (job, op) in seen_ops:
            return False, f"Duplicate operation: job {job} op {op}"
        seen_ops.add((job, op))

        # ---------- machine eligibility ----------
        if (job, op) not in processing_times:
            return False, f"Unknown operation: job {job} op {op}"

        if m not in processing_times[(job, op)]:
            return False, f"Ineligible machine {m} for job {job} op {op}"

        # ---------- processing time ----------
        expected_p = processing_times[(job, op)][m]
        if abs((e - s) - expected_p) > 1e-6:
            return False, f"Wrong processing time: job {job} op {op}"

        job_ops.setdefault(job, []).append((op, s, e))
        machine_tasks.setdefault(m, []).append((s, e, job, op))

    # ---------- completeness ----------
    for job in ops_per_job:
        for op in range(ops_per_job[job]):
            if (job, op) not in seen_ops:
                return False, f"Missing operation: job {job} op {op}"

    # ---------- precedence constraints ----------
    for job, ops in job_ops.items():
        ops.sort(key=lambda x: x[0])  # sort by op id
        for i in range(len(ops) - 1):
            _, _, end_i = ops[i]
            _, start_j, _ = ops[i + 1]
            if start_j < end_i - 1e-6:
                return False, f"Precedence violation in job {job}"

    # ---------- machine capacity ----------
    for m, tasks in machine_tasks.items():
        tasks.sort(key=lambda x: x[0])  # sort by start time
        for i in range(len(tasks) - 1):
            _, end_i, _, _ = tasks[i]
            start_j, _, _, _ = tasks[i + 1]
            if start_j < end_i - 1e-6:
                return False, f"Machine conflict on machine {m}"

    return True, "OK"


def compute_makespan(schedule_dict):
    """
    Compute the makespan for a given schedule dictionary.

    Args:
        schedule_dict (dict): Schedule dictionary with job operations

    Returns:
        float: Makespan or infinity if invalid
    """
    try:
        max_end_time = 0
        for job_id, operations in schedule_dict.items():
            for op in operations:
                if op['end'] > max_end_time:
                    max_end_time = op['end']
        return max_end_time
    except Exception as e:
        return float('inf')


def evaluate_vanilla(args, pipe, eval_dataset):
    """
    Evaluate the model using vanilla evaluation.

    Args:
        args: Command line arguments
        pipe: Text generation pipeline
        eval_dataset: The evaluation dataset

    Returns:
        tuple: (feasibility_rate, mean_optimality_gap, std_optimality_gap)
    """
    predictions = []
    labels = [item['output'] for item in eval_dataset]

    # Get generation kwargs
    generation_kwargs = get_generation_kwargs(
        pipe.tokenizer, 'vanilla', temperature=args.temperature, max_new_tokens=args.max_new_tokens
    )

    # Generate a single solution for each prompt
    for idx in tqdm(range(args.num_samples)):
        prompt = prepare_prompt(eval_dataset, idx)
        generation = pipe(prompt, **generation_kwargs)
        predictions.append(generation[0]['generated_text'])

    # Evaluate the predictions
    fea_rate, opt_gap, std_gap = compute_metric_fjsp(predictions, labels, eval_dataset)

    return fea_rate, opt_gap, std_gap


def evaluate_best_of_n(args, pipe, eval_dataset):
    """
    Evaluate the model using Best-of-N evaluation.

    Args:
        args: Command line arguments
        pipe: Text generation pipeline
        eval_dataset: The evaluation dataset

    Returns:
        tuple: (feasibility_rate, mean_optimality_gap, std_optimality_gap)
    """
    batch_size = args.batch_size
    n = args.best_of_n
    indices = range(args.num_samples)

    # Get generation kwargs
    generation_kwargs = get_generation_kwargs(
        pipe.tokenizer, 'best_of_n', n=n, temperature=args.temperature,
        top_p=args.top_p, max_new_tokens=args.max_new_tokens
    )

    # Prepare labels and predictions
    labels = [item['output'] for item in eval_dataset]
    predictions = []

    # Evaluate in batches
    for start_idx in tqdm(range(0, len(indices), batch_size)):
        end_idx = min(start_idx + batch_size, len(indices))
        batch_indices = list(indices)[start_idx:end_idx]

        # Build batch prompts
        batch_prompts = [prepare_prompt(eval_dataset, idx) for idx in batch_indices]

        # Generate best-of-N solutions for each prompt in the batch
        raw_generations = pipe(batch_prompts, **generation_kwargs)

        # Regroup generations by each prompt
        grouped_generations = [
            raw_generations[i * n : (i + 1) * n]
            for i in range(len(batch_prompts))
        ]

        # For each example in the batch, pick the best solution
        for i, idx in enumerate(batch_indices):
            # Extract all candidate completions for this example
            completions = [
                gen["generated_text"] for gen in grouped_generations[i]
            ]

            # Select the best solution (lowest makespan)
            best_completion = select_best_solution(completions, labels[idx])

            predictions.append(best_completion)

    # Evaluate the predictions
    fea_rate, opt_gap, std_gap = compute_metric_fjsp(predictions, labels, eval_dataset)

    return fea_rate, opt_gap, std_gap


def select_best_solution(completions, ground_truth):
    """
    Select the best solution from the generated completions based on makespan.

    Args:
        completions (list): List of generated completions
        ground_truth (str): Ground truth for the current instance

    Returns:
        str: The best completion
    """
    best_makespan = float('inf')
    best_completion = completions[0]

    # Parse ground truth makespan
    gt_schedule = extract_json_from_text(ground_truth)
    gt_makespan = compute_makespan(gt_schedule) if gt_schedule else float('inf')

    # Evaluate each completion
    for completion in completions:
        schedule = extract_json_from_text(completion)
        if schedule:
            makespan = compute_makespan(schedule)
            if makespan != float('inf') and makespan < best_makespan:
                best_makespan = makespan
                best_completion = completion

    return best_completion

def check_fjsp_feasibility(
    schedule,
    processing_times,
    ops_per_job
):
    """
    Returns:
        feasible (bool)
        reason (str)
    """

    # ---------- 基础结构 ----------
    seen_ops = set()
    job_ops = {}          # job -> list of (op, start, end)
    machine_tasks = {}    # machine -> list of (start, end, job, op)

    for task in schedule:
        job = task["job"]
        op = task["op"]
        m = task["machine"]
        s = task["start"]
        e = task["end"]

        # ---------- 时间合法 ----------
        if s < 0 or e <= s:
            return False, f"Invalid time interval: job {job} op {op}"

        # ---------- operation 唯一 ----------
        if (job, op) in seen_ops:
            return False, f"Duplicate operation: job {job} op {op}"
        seen_ops.add((job, op))

        # ---------- machine eligibility ----------
        if (job, op) not in processing_times:
            return False, f"Unknown operation: job {job} op {op}"

        if m not in processing_times[(job, op)]:
            return False, f"Ineligible machine {m} for job {job} op {op}"

        # ---------- processing time ----------
        expected_p = processing_times[(job, op)][m]
        if abs((e - s) - expected_p) > 1e-6:
            return False, f"Wrong processing time: job {job} op {op}"

        job_ops.setdefault(job, []).append((op, s, e))
        machine_tasks.setdefault(m, []).append((s, e, job, op))

    # ---------- completeness ----------
    for job in ops_per_job:
        for op in range(ops_per_job[job]):
            if (job, op) not in seen_ops:
                return False, f"Missing operation: job {job} op {op}"

    # ---------- precedence constraints ----------
    for job, ops in job_ops.items():
        ops.sort(key=lambda x: x[0])  # sort by op id
        for i in range(len(ops) - 1):
            _, _, end_i = ops[i]
            _, start_j, _ = ops[i + 1]
            if start_j < end_i - 1e-6:
                return False, f"Precedence violation in job {job}"

    # ---------- machine capacity ----------
    for m, tasks in machine_tasks.items():
        tasks.sort(key=lambda x: x[0])  # sort by start time
        for i in range(len(tasks) - 1):
            _, end_i, _, _ = tasks[i]
            start_j, _, _, _ = tasks[i + 1]
            if start_j < end_i - 1e-6:
                return False, f"Machine conflict on machine {m}"

    return True, "OK"

def compute_metric_fjsp(predictions, labels, eval_dataset):
    """
    Compute custom feasibility and optimality gap metrics for FJSP.

    Args:
        predictions: A list of full decoded strings (including prompt + response).
        labels: A list of reference/label strings (including prompt + gold solution).
        eval_dataset: The evaluation dataset containing input text for parsing problem instances.

    Returns:
        tuple: (feasibility_rate, mean_optimality_gap, std_optimality_gap)
    """
    gaps = []
    infeasibility = 0

    for i, prediction_full_text in enumerate(predictions):

        # Extract and parse predicted schedule
        pred_schedule = extract_json_from_text(prediction_full_text)

        # Extract and parse ground truth schedule
        gt_schedule = extract_json_from_text(labels[i])

        if pred_schedule is None or gt_schedule is None:
            infeasibility += 1
            continue

        # Parse problem instance from input text
        input_text = eval_dataset[i]['input']
        processing_times, ops_per_job = parse_problem_instance(input_text)

        if processing_times is None or ops_per_job is None:
            print(f"Warning: Failed to parse problem instance for sample {i}")
            infeasibility += 1
            continue

        # Convert schedule format from dict to list for compatibility
        # Expected format: {"job_0": [...], "job_1": [...]}
        # Convert to: [{"job": 0, "op": 0, ...}, {"job": 0, "op": 1, ...}, ...]
        pred_schedule_list = []
        for job_key, operations in pred_schedule.items():
            job_id = int(job_key.split('_')[1]) if '_' in job_key else int(job_key)
            for op in operations:
                pred_schedule_list.append({
                    "job": job_id,
                    "op": op["operation_id"],
                    "machine": op["machine"],
                    "start": op["start"],
                    "end": op["end"]
                })

        gt_schedule_list = []
        for job_key, operations in gt_schedule.items():
            job_id = int(job_key.split('_')[1]) if '_' in job_key else int(job_key)
            for op in operations:
                gt_schedule_list.append({
                    "job": job_id,
                    "op": op["operation_id"],
                    "machine": op["machine"],
                    "start": op["start"],
                    "end": op["end"]
                })

        # ---------- feasibility check ----------
        pred_ok, pred_reason = check_fjsp_feasibility(
            pred_schedule_list,
            processing_times,
            ops_per_job
        )

        gt_ok, _ = check_fjsp_feasibility(
            gt_schedule_list,
            processing_times,
            ops_per_job
        )

        if not pred_ok or not gt_ok:
            if not pred_ok:
                print(f"Sample {i} prediction infeasible: {pred_reason}")
            infeasibility += 1
            continue

        # ---------- makespan ----------
        pred_makespan = compute_makespan_safe(pred_schedule)
        gt_makespan = compute_makespan_safe(gt_schedule)

        if pred_makespan == float('inf') or gt_makespan == float('inf'):
            infeasibility += 1
            continue

        gap = (pred_makespan - gt_makespan) / gt_makespan
        gaps.append(gap)

    feasibility_rate = 1 - infeasibility / len(predictions)

    if len(gaps) == 0:
        mean_gap = float('inf')
        std_gap = 0.0
    else:
        mean_gap = sum(gaps) / len(gaps)
        std_gap = np.std(gaps) if len(gaps) > 1 else 0.0

    return feasibility_rate, mean_gap, std_gap


def main():
    """Main function to run the evaluation."""
    args = parse_args()

    print("=" * 80)
    print("FJSP EVALUATION")
    print("=" * 80)
    print(f"Evaluation method: {args.eval_method}")
    print(f"Model: {args.model_path}")
    print(f"Test file: {args.test_file}")
    print(f"Number of samples: {args.num_samples}")

    if args.eval_method == 'best_of_n':
        print(f"Best-of-N: {args.best_of_n}")
        print(f"Batch size: {args.batch_size}")
        print(f"Temperature: {args.temperature}")
        print(f"Top-p: {args.top_p}")

    print("=" * 80)

    # Load model, tokenizer, and pipeline
    _, tokenizer, pipe = load_model_and_tokenizer(args.model_path)

    # Load test dataset
    eval_dataset = load_test_dataset(args.test_file)

    # Evaluate using the specified method
    if args.eval_method == 'vanilla':
        fea_rate, opt_gap, std_gap = evaluate_vanilla(args, pipe, eval_dataset)
    else:  # best_of_n
        fea_rate, opt_gap, std_gap = evaluate_best_of_n(args, pipe, eval_dataset)

    # Print metrics
    print("\n" + "=" * 80)
    print("EVALUATION RESULTS")
    print("=" * 80)
    print(f"Feasibility Rate: {fea_rate:.4f} ({fea_rate*100:.2f}%)")
    print(f"Mean Optimality Gap: {opt_gap:.4f} ({opt_gap*100:.2f}%)")
    print(f"Std Optimality Gap: {std_gap:.4f}")
    print("=" * 80)


if __name__ == "__main__":
    main()