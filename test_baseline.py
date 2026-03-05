#!/usr/bin/env python3
"""
Test the baseline (untrained) model to see how it performs without fine-tuning
"""
import torch
import json
import random
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_baseline_model(model_name):
    """Load the baseline (untrained) model"""
    print(f"Loading baseline model: {model_name}")
    print("This is the original model WITHOUT FJSP fine-tuning...\n")

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True
    )

    print("✅ Baseline model loaded successfully!\n")
    return model, tokenizer


def load_test_data(test_file):
    """Load test data"""
    print(f"Loading test data from: {test_file}")
    with open(test_file, 'r', encoding='utf-8') as f:
        test_data = json.load(f)
    print(f"✅ Test dataset size: {len(test_data)}\n")
    return test_data


def format_prompt(instruction, input_text):
    """Format the prompt using Alpaca style"""
    alpaca_prompt = """Below is an instruction describing a combinatorial optimization problem. It is paired with an input that provides the data of the instance.
    Your task is to produce a feasible solution that optimizes (minimizes or maximizes) the given objective.

    ### Instruction:{}

    ### Input:{}

    ### Response:{}"""
    return alpaca_prompt.format(instruction, input_text, "")


def compute_makespan(schedule_dict):
    """Compute the makespan for a given schedule"""
    try:
        max_end_time = 0
        for job_id, operations in schedule_dict.items():
            for op in operations:
                if op['end'] > max_end_time:
                    max_end_time = op['end']
        return max_end_time
    except:
        return float('inf')


def print_comparison(example, pred_schedule, pred_makespan, gt_schedule, gt_makespan, idx):
    """Print detailed comparison"""
    print("=" * 120)
    print(f"🧪 BASELINE MODEL TEST: Sample #{idx} (UNTRAINED MODEL)")
    print("=" * 120)

    # Display problem description
    print(f"\n📋 PROBLEM DESCRIPTION")
    print(f"Instruction: {example['instruction']}")
    print(f"\nInput (first 500 chars):")
    print(example['input'][:500] + "...")

    # Display model output
    print(f"\n" + "=" * 120)
    print(f"🤖 BASELINE MODEL OUTPUT (Untrained)")
    print("=" * 120)
    if pred_schedule:
        print(f"Valid JSON: ✓")
        print(f"Makespan: {pred_makespan}")
        print(f"\nGenerated Schedule:")
        print(json.dumps(pred_schedule, indent=2, sort_keys=True))
    else:
        print(f"Valid JSON: ✗")
        print(f"\nRaw output (first 800 chars):")
        if pred_makespan != float('inf'):
            print(pred_makespan[:800])
        else:
            print("Failed to parse valid JSON")
            print("\nTrying to show raw prediction...")
            print("(See full output in the generation section)")

    # Display ground truth
    print(f"\n" + "=" * 120)
    print(f"🎯 GROUND TRUTH (Optimal Solution)")
    print("=" * 120)
    if gt_schedule:
        print(f"Valid JSON: ✓")
        print(f"Makespan: {gt_makespan}")
        print(f"\nOptimal Schedule:")
        print(json.dumps(gt_schedule, indent=2, sort_keys=True))
    else:
        print(f"Valid JSON: ✗")
        print(f"\nRaw output:")
        print(example['output'][:500])

    # Detailed comparison
    if pred_schedule and gt_schedule:
        print(f"\n" + "=" * 120)
        print(f"📊 DETAILED COMPARISON")
        print("=" * 120)

        gap = (pred_makespan - gt_makespan) / gt_makespan * 100

        print(f"\n📈 Makespan Comparison:")
        print(f"  Baseline Makespan: {pred_makespan}")
        print(f"  Optimal Makespan:   {gt_makespan}")
        print(f"  Difference:         {pred_makespan - gt_makespan}")
        print(f"  Optimality Gap:     {gap:.2f}%")

        # Evaluate performance
        print(f"\n🎯 Performance Evaluation:")
        if gap < 0:
            print(f"  ⭐⭐⭐⭐⭐ EXCELLENT: Baseline solution is BETTER than optimal!")
        elif gap < 1:
            print(f"  ⭐⭐⭐⭐⭐ PERFECT: Baseline solution is essentially optimal (<1%)")
        elif gap < 5:
            print(f"  ⭐⭐⭐⭐ Very Good: Baseline solution is close to optimal (<5%)")
        elif gap < 10:
            print(f"  ⭐⭐⭐ Good: Baseline solution is reasonable (<10%)")
        elif gap < 20:
            print(f"  ⭐⭐ Fair: Baseline solution is acceptable (<20%)")
        elif gap < 50:
            print(f"  ⭐ Poor: Baseline solution needs improvement (<50%)")
        else:
            print(f"  ✗ Very Poor: Baseline solution is far from optimal (>50%)")

        # Compare job by job
        print(f"\n🔍 Job-by-Job Analysis:")
        all_jobs = set(list(pred_schedule.keys()) + list(gt_schedule.keys()))

        for job_id in sorted(all_jobs):
            print(f"\n  {job_id}:")
            if job_id in pred_schedule and job_id in gt_schedule:
                pred_ops = pred_schedule[job_id]
                gt_ops = gt_schedule[job_id]

                # Check if number of operations match
                if len(pred_ops) == len(gt_ops):
                    print(f"    ✓ Number of operations: {len(pred_ops)}")
                else:
                    print(f"    ✗ Number of operations mismatch: {len(pred_ops)} vs {len(gt_ops)}")

                # Compare each operation
                for i, (pred_op, gt_op) in enumerate(zip(pred_ops, gt_ops)):
                    print(f"    Operation {i}:")
                    print(f"      Machine:  {pred_op['machine']} (GT: {gt_op['machine']}) {'✓' if pred_op['machine'] == gt_op['machine'] else '✗'}")
                    print(f"      Start:    {pred_op['start']} (GT: {gt_op['start']}) {'✓' if pred_op['start'] == gt_op['start'] else 'Δ' if abs(pred_op['start'] - gt_op['start']) <= 5 else '✗'}")
                    print(f"      End:      {pred_op['end']} (GT: {gt_op['end']}) {'✓' if pred_op['end'] == gt_op['end'] else 'Δ' if abs(pred_op['end'] - gt_op['end']) <= 5 else '✗'}")
            else:
                print(f"    ✗ Job not in both solutions")

    print(f"\n" + "=" * 120 + "\n")


def main():
    """Main function"""
    # Configuration
    baseline_model_name = "unsloth/Qwen2.5-3B"  # Original untrained model
    test_file = "./data/fjsp/fjsp_test.json"

    # Load baseline model and data
    model, tokenizer = load_baseline_model(baseline_model_name)
    test_data = load_test_data(test_file)

    # Randomly select a sample
    random_idx = random.randint(0, len(test_data) - 1)
    print(f"🎲 Randomly selected sample #{random_idx} from {len(test_data)} test samples\n")

    example = test_data[random_idx]

    # Format prompt
    prompt = format_prompt(example['instruction'], example['input'])

    # Tokenize
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=20000).to(model.device)

    # Generate
    print("🔄 Generating solution with BASELINE (untrained) model...")
    print("(This may take longer as the model hasn't learned FJSP patterns)\n")

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=30000,
            do_sample=False,
        )

    # Decode
    prediction = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # Show a preview of the raw output
    print("=" * 120)
    print("📝 RAW MODEL OUTPUT (First 1000 chars)")
    print("=" * 120)
    response_start = prediction.find("### Response:")
    if response_start != -1:
        response = prediction[response_start + len("### Response:"):].strip()
        print(response[:1000])
        if len(response) > 1000:
            print("... (output truncated)")
    else:
        print(prediction[:1000])
        if len(prediction) > 1000:
            print("... (output truncated)")
    print("\n")

    # Extract response
    if response_start != -1:
        response = prediction[response_start + len("### Response:"):].strip()
    else:
        response = prediction

    # Parse predictions
    try:
        pred_schedule = json.loads(response)
        pred_makespan = compute_makespan(pred_schedule)
    except:
        pred_schedule = None
        pred_makespan = response  # Store raw response for display

    # Parse ground truth
    try:
        gt_schedule = json.loads(example['output'])
        gt_makespan = compute_makespan(gt_schedule)
    except:
        gt_schedule = None
        gt_makespan = float('inf')

    # Print comparison
    print_comparison(example, pred_schedule, pred_makespan, gt_schedule, gt_makespan, random_idx)

    print("✅ Baseline model test completed!")
    print("\n" + "=" * 120)
    print("💡 INSIGHT: Compare this with your trained model to see the improvement!")
    print("=" * 120)


if __name__ == "__main__":
    main()