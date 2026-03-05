#!/usr/bin/env python3
"""
Compare solutions for FJSP:
1. Dataset ground truth
2. Current model solution
3. OR-Tools CP-SAT optimal solution
"""
import argparse
import torch
import json
import random
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from ortools.sat.python import cp_model
import sys
from pathlib import Path

# Add parent directory to path to import eval_fjsp functions
sys.path.insert(0, str(Path(__file__).parent))
from eval_fjsp import (
    check_fjsp_feasibility,
    parse_problem_instance,
    extract_json_from_text,
    compute_makespan,
    prepare_prompt
)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Compare FJSP solutions')

    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to the trained model checkpoint')
    parser.add_argument('--test_file', type=str, default='./data/fjsp/fjsp_test.json',
                        help='Path to test data file')
    parser.add_argument('--random_seed', type=int, default=42,
                        help='Random seed for sampling')
    parser.add_argument('--max_new_tokens', type=int, default=30000,
                        help='Maximum tokens to generate')
    parser.add_argument('--ortools_time_limit', type=int, default=300,
                        help='Time limit for OR-Tools solver in seconds (0 for no limit)')

    return parser.parse_args()


def load_model_and_tokenizer(model_path):
    """Load the model and tokenizer."""
    print(f"Loading model from: {model_path}")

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
    """Load the test dataset."""
    print(f"Loading test data from: {test_file}")
    with open(test_file, 'r', encoding='utf-8') as f:
        test_data = json.load(f)
    print(f"Test dataset size: {len(test_data)}")
    return test_data


def sample_random_task(test_dataset, random_seed=42):
    """Sample a random task from test dataset."""
    random.seed(random_seed)
    idx = random.randint(0, len(test_dataset) - 1)
    sample = test_dataset[idx]
    print(f"\nRandomly sampled task index: {idx}")
    return idx, sample


def generate_model_solution(pipe, sample, max_new_tokens=30000):
    """Generate solution using the current model."""
    print("\nGenerating model solution...")
    prompt = prepare_prompt([sample], 0)

    generation_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "temperature": 0.1,
        "eos_token_id": pipe.tokenizer.eos_token_id,
        "pad_token_id": pipe.tokenizer.pad_token_id if pipe.tokenizer.pad_token_id is not None else pipe.tokenizer.eos_token_id
    }

    generation = pipe(prompt, **generation_kwargs)
    model_output = generation[0]['generated_text']

    # Extract JSON from output
    model_schedule = extract_json_from_text(model_output)

    return model_schedule, model_output


def solve_with_ortools(sample, time_limit=300):
    """
    Solve FJSP using OR-Tools CP-SAT to find optimal solution.

    Args:
        sample: Sample dict containing input
        time_limit: Time limit in seconds (0 for no limit)

    Returns:
        dict: Optimal schedule or None if failed
    """
    print(f"\nSolving with OR-Tools CP-SAT (time_limit={time_limit}s)...")

    # Parse problem instance
    processing_times, ops_per_job = parse_problem_instance(sample['input'])

    if processing_times is None or ops_per_job is None:
        print("Failed to parse problem instance for OR-Tools")
        return None

    # Create CP-SAT model
    model = cp_model.CpModel()

    # Extract jobs and machines
    jobs = sorted(list(ops_per_job.keys()))
    machines = set()
    for (job, op), machine_dict in processing_times.items():
        machines.update(machine_dict.keys())
    machines = sorted(list(machines))

    num_jobs = len(jobs)
    num_machines = len(machines)

    print(f"  Jobs: {num_jobs}, Machines: {num_machines}")

    # Create variables
    # For each operation, we need to choose a machine and start time
    op_vars = {}  # (job, op) -> (machine_var, start_var, end_var, duration_var)
    op_intervals = {}  # (job, op) -> interval_var

    for job in jobs:
        for op in range(ops_per_job[job]):
            # Create machine selection variable (only eligible machines)
            eligible_machines = list(processing_times[(job, op)].keys())
            machine_var = model.NewIntVarFromDomain(
                cp_model.Domain.FromValues(eligible_machines),
                f'machine_{job}_{op}'
            )

            # Create start time variable
            start_var = model.NewIntVar(0, 1000000, f'start_{job}_{op}')

            # Create end time variable
            end_var = model.NewIntVar(0, 1000000, f'end_{job}_{op}')

            # Create duration variable
            duration_var = model.NewIntVar(0, 1000000, f'duration_{job}_{op}')

            op_vars[(job, op)] = (machine_var, start_var, end_var, duration_var)

            # Create interval variable - duration depends on machine selection
            # Use allowed assignments to enforce: duration = processing_times[(job, op)][machine]
            allowed_assignments = [(m, processing_times[(job, op)][m]) for m in eligible_machines]
            model.AddAllowedAssignments([machine_var, duration_var], allowed_assignments)

            # Create interval
            interval_var = model.NewIntervalVar(start_var, duration_var, end_var, f'interval_{job}_{op}')
            op_intervals[(job, op)] = interval_var

    # Add precedence constraints
    for job in jobs:
        for op in range(ops_per_job[job] - 1):
            _, start_i, end_i, _ = op_vars[(job, op)]
            _, start_j, _, _ = op_vars[(job, op + 1)]
            model.Add(start_j >= end_i)

    # Add machine capacity constraints (no overlapping on same machine)
    # For each machine, create optional intervals and add no-overlap constraint
    for m in machines:
        intervals_on_machine = []
        for (job, op), interval in op_intervals.items():
            if m in processing_times[(job, op)]:
                # Create a boolean for whether this operation uses this machine
                uses_machine = model.NewBoolVar(f'uses_{job}_{op}_machine_{m}')
                machine_var, _, _, _ = op_vars[(job, op)]

                # Reify the equality: machine_var == m
                model.Add(machine_var == m).OnlyEnforceIf(uses_machine)
                model.Add(machine_var != m).OnlyEnforceIf(uses_machine.Not())

                # Create optional interval that is present only if uses_machine is true
                # Use the duration variable from op_vars[3]
                optional_interval = model.NewOptionalIntervalVar(
                    op_vars[(job, op)][1],  # start
                    op_vars[(job, op)][3],  # duration
                    op_vars[(job, op)][2],  # end
                    uses_machine,  # presence
                    f'interval_{job}_{op}_m{m}'
                )
                intervals_on_machine.append(optional_interval)

        if intervals_on_machine:
            model.AddNoOverlap(intervals_on_machine)

    # Objective: minimize makespan
    makespan = model.NewIntVar(0, 1000000, 'makespan')
    for job in jobs:
        last_op = ops_per_job[job] - 1
        _, _, end_var, _ = op_vars[(job, last_op)]
        model.Add(makespan >= end_var)

    model.Minimize(makespan)

    # Solve
    solver = cp_model.CpSolver()

    if time_limit > 0:
        solver.parameters.max_time_in_seconds = time_limit
        print(f"  Time limit: {time_limit}s")
    else:
        print(f"  No time limit (will run until optimal)")

    solver.parameters.log_search_progress = False
    solver.parameters.num_search_workers = 8
    solver.parameters.log_to_stdout = False  # 禁用所有日志输出到标准输出

    status = solver.Solve(model)

    if status == cp_model.OPTIMAL or status == cp_model.FEASIBLE:
        print(f"  Solver status: {solver.StatusName(status)}")
        print(f"  Optimal makespan: {solver.Value(makespan)}")

        # Extract solution
        schedule = {}
        for job in jobs:
            job_key = f"job_{job}"
            schedule[job_key] = []

            for op in range(ops_per_job[job]):
                machine_var, start_var, end_var, _ = op_vars[(job, op)]
                machine = solver.Value(machine_var)
                start = solver.Value(start_var)
                end = solver.Value(end_var)

                schedule[job_key].append({
                    "operation_id": op,
                    "machine": machine,
                    "start": start,
                    "end": end
                })

        return schedule
    else:
        print(f"  Solver failed: {solver.StatusName(status)}")
        return None


def evaluate_schedule(schedule, sample):
    """Evaluate a schedule and return makespan and feasibility."""
    if schedule is None:
        return None, False, "Schedule is None"

    # Parse problem instance
    processing_times, ops_per_job = parse_problem_instance(sample['input'])

    if processing_times is None or ops_per_job is None:
        return None, False, "Failed to parse problem instance"

    # Convert to list format
    schedule_list = []
    for job_key, operations in schedule.items():
        job_id = int(job_key.split('_')[1]) if '_' in job_key else int(job_key)
        for op in operations:
            schedule_list.append({
                "job": job_id,
                "op": op["operation_id"],
                "machine": op["machine"],
                "start": op["start"],
                "end": op["end"]
            })

    # Check feasibility
    feasible, reason = check_fjsp_feasibility(
        schedule_list,
        processing_times,
        ops_per_job
    )

    if not feasible:
        return None, False, reason

    # Compute makespan
    makespan = compute_makespan(schedule)

    return makespan, True, "OK"


def print_schedule_details(schedule, title):
    """Print detailed schedule information."""
    print(f"\n{title}")
    print("-" * 80)
    if schedule is None:
        print("Schedule is None")
        return
    
    for job_key, operations in sorted(schedule.items()):
        print(f"{job_key}:")
        for op in operations:
            print(f"  Op {op['operation_id']}: Machine {op['machine']}, Start {op['start']}, End {op['end']}")


def print_comparison(sample_idx, sample, gt_schedule, model_schedule, ortools_schedule):
    """Print comparison of three solutions."""
    print("\n" + "=" * 80)
    print("COMPARISON RESULTS")
    print("=" * 80)
    print(f"Task Index: {sample_idx}")
    print(f"Grouping: {sample['grouping']}")

    # Print detailed schedules
    print_schedule_details(gt_schedule, "1. DATASET GROUND TRUTH")
    print_schedule_details(model_schedule, "2. MODEL SOLUTION")
    print_schedule_details(ortools_schedule, "3. OR-TOOLS CP-SAT OPTIMAL SOLUTION")

    # Evaluate ground truth
    print("\n" + "=" * 80)
    print("EVALUATION SUMMARY")
    print("=" * 80)
    
    print("\n" + "-" * 80)
    print("1. DATASET GROUND TRUTH")
    print("-" * 80)
    gt_makespan, gt_feasible, gt_reason = evaluate_schedule(gt_schedule, sample)
    if gt_feasible:
        print(f"Status: FEASIBLE")
        print(f"Makespan: {gt_makespan}")
    else:
        print(f"Status: INFEASIBLE - {gt_reason}")

    # Evaluate model solution
    print("\n" + "-" * 80)
    print("2. MODEL SOLUTION")
    print("-" * 80)
    model_makespan, model_feasible, model_reason = evaluate_schedule(model_schedule, sample)
    if model_feasible:
        print(f"Status: FEASIBLE")
        print(f"Makespan: {model_makespan}")
        if gt_feasible:
            gap = (model_makespan - gt_makespan) / gt_makespan * 100
            print(f"Gap vs Ground Truth: {gap:+.2f}%")
    else:
        print(f"Status: INFEASIBLE - {model_reason}")

    # Evaluate OR-Tools solution
    print("\n" + "-" * 80)
    print("3. OR-TOOLS CP-SAT OPTIMAL SOLUTION")
    print("-" * 80)
    ortools_makespan, ortools_feasible, ortools_reason = evaluate_schedule(ortools_schedule, sample)
    if ortools_feasible:
        print(f"Status: FEASIBLE")
        print(f"Makespan: {ortools_makespan}")
        if gt_feasible:
            gap = (ortools_makespan - gt_makespan) / gt_makespan * 100
            print(f"Gap vs Ground Truth: {gap:+.2f}%")
        if model_feasible:
            gap = (model_makespan - ortools_makespan) / ortools_makespan * 100
            print(f"Gap vs Model: {gap:+.2f}%")
    else:
        print(f"Status: INFEASIBLE - {ortools_reason}")

    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)

    if gt_feasible and model_feasible and ortools_feasible:
        print(f"Ground Truth Makespan: {gt_makespan}")
        print(f"Model Makespan: {model_makespan}")
        print(f"OR-Tools Optimal Makespan: {ortools_makespan}")
        print(f"\nModel Optimality Gap: {(model_makespan - ortools_makespan) / ortools_makespan * 100:+.2f}%")
        print(f"Ground Truth Optimality Gap: {(gt_makespan - ortools_makespan) / ortools_makespan * 100:+.2f}%")

        if model_makespan == ortools_makespan:
            print("\n✓ Model found the OPTIMAL solution!")
        elif gt_makespan == ortools_makespan:
            print("\n✓ Ground Truth is OPTIMAL!")
            print(f"  Model is {model_makespan - ortools_makespan} units away from optimal")
        else:
            print(f"\n  Ground Truth is {gt_makespan - ortools_makespan} units away from optimal")
            print(f"  Model is {model_makespan - ortools_makespan} units away from optimal")

    print("=" * 80)


def main():
    """Main function."""
    args = parse_args()

    print("=" * 80)
    print("FJSP SOLUTION COMPARISON")
    print("=" * 80)
    print(f"Model: {args.model_path}")
    print(f"Test file: {args.test_file}")
    print(f"Random seed: {args.random_seed}")
    print(f"OR-Tools time limit: {args.ortools_time_limit}s")
    print("=" * 80)

    # Load model
    print("\nLoading model...")
    _, _, pipe = load_model_and_tokenizer(args.model_path)

    # Load test dataset
    print("\nLoading test dataset...")
    test_dataset = load_test_dataset(args.test_file)

    # Sample random task
    print("\nSampling random task...")
    sample_idx, sample = sample_random_task(test_dataset, args.random_seed)

    # Get ground truth from dataset
    gt_schedule = extract_json_from_text(sample['output'])

    # Generate model solution
    model_schedule, model_output = generate_model_solution(pipe, sample, args.max_new_tokens)

    # Solve with OR-Tools
    ortools_schedule = solve_with_ortools(sample, args.ortools_time_limit)

    # Print comparison
    print_comparison(sample_idx, sample, gt_schedule, model_schedule, ortools_schedule)


if __name__ == "__main__":
    main()