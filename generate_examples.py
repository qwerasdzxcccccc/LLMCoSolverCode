#!/usr/bin/env python3
"""
Generate and display examples from the trained FJSP model
"""
import torch
import json
from unsloth import FastLanguageModel
from tqdm import tqdm


def load_model(model_path):
    """Load the trained model"""
    print(f"Loading model from: {model_path}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_path,
        max_seq_length=20000,
        dtype=None,
        load_in_4bit=False,
    )
    FastLanguageModel.for_inference(model)
    print("Model loaded successfully!\n")
    return model, tokenizer


def load_test_data(test_file):
    """Load test data"""
    print(f"Loading test data from: {test_file}")
    with open(test_file, 'r', encoding='utf-8') as f:
        test_data = json.load(f)
    print(f"Test dataset size: {len(test_data)}\n")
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


def generate_example(model, tokenizer, example, idx):
    """Generate and display one example"""
    print("=" * 100)
    print(f"EXAMPLE {idx + 1}")
    print("=" * 100)

    # Display problem description
    print("\n📋 PROBLEM DESCRIPTION:")
    print(f"Instruction: {example['instruction']}")
    print(f"\nInput (first 300 chars):\n{example['input'][:300]}...")

    # Format prompt
    prompt = format_prompt(example['instruction'], example['input'])

    # Tokenize
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=20000).to(model.device)

    # Generate
    print("\n🔄 Generating solution...")
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=30000,
            do_sample=False,
        )

    # Decode
    prediction = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # Extract response
    response_start = prediction.find("### Response:")
    if response_start != -1:
        response = prediction[response_start + len("### Response:"):].strip()
    else:
        response = prediction

    # Try to parse as JSON
    try:
        predicted_schedule = json.loads(response)
        pred_makespan = compute_makespan(predicted_schedule)
        json_valid = True
    except:
        predicted_schedule = None
        pred_makespan = float('inf')
        json_valid = False

    # Parse ground truth
    try:
        gt_schedule = json.loads(example['output'])
        gt_makespan = compute_makespan(gt_schedule)
        gt_valid = True
    except:
        gt_schedule = None
        gt_makespan = float('inf')
        gt_valid = False

    # Display results
    print("\n✅ MODEL OUTPUT:")
    if json_valid:
        print(f"Valid JSON: Yes")
        print(f"Makespan: {pred_makespan}")
        print(f"\nSchedule (formatted):")
        print(json.dumps(predicted_schedule, indent=2))
    else:
        print(f"Valid JSON: No")
        print(f"\nRaw output (first 500 chars):\n{response[:500]}...")

    print("\n🎯 GROUND TRUTH:")
    if gt_valid:
        print(f"Valid JSON: Yes")
        print(f"Makespan: {gt_makespan}")
        print(f"\nSchedule (formatted):")
        print(json.dumps(gt_schedule, indent=2))
    else:
        print(f"Valid JSON: No")
        print(f"\nRaw output (first 300 chars):\n{example['output'][:300]}...")

    # Compare
    if json_valid and gt_valid:
        gap = (pred_makespan - gt_makespan) / gt_makespan * 100
        print(f"\n📊 COMPARISON:")
        print(f"Optimality Gap: {gap:.2f}%")
        if gap < 0:
            print(f"⭐ EXCELLENT: Model solution is BETTER than ground truth!")
        elif gap < 5:
            print(f"✨ Very Good: Model solution is close to optimal (<5%)")
        elif gap < 10:
            print(f"✓ Good: Model solution is reasonable (<10%)")
        else:
            print(f"⚠️  Fair: Model solution has room for improvement")

    print("\n" + "=" * 100 + "\n")


def main():
    """Main function"""
    # Configuration
    model_path = "output_alpha64_r64_fjsp_train_embed_tok_False_seq20000_b4_ep1/checkpoint-98"
    test_file = "./data/fjsp/fjsp_test.json"
    num_examples = 3

    # Load model and data
    model, tokenizer = load_model(model_path)
    test_data = load_test_data(test_file)

    # Generate examples
    print(f"\nGenerating {num_examples} examples...\n")

    for i in range(min(num_examples, len(test_data))):
        generate_example(model, tokenizer, test_data[i], i)

    print("✅ All examples generated successfully!")


if __name__ == "__main__":
    main()