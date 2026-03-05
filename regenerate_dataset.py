#!/usr/bin/env python3
"""
Regenerate FJSP dataset:
1. Backup old datasets
2. Filter out infeasible samples
3. Split into train/test with 9:1 ratio
"""
import json
import os
import shutil
from pathlib import Path
import sys

# Add parent directory to path to import eval_fjsp functions
sys.path.insert(0, str(Path(__file__).parent))
from eval_fjsp import check_fjsp_feasibility, parse_problem_instance, extract_json_from_text


def backup_old_datasets(data_dir):
    """Backup old dataset files."""
    backup_dir = os.path.join(data_dir, "old_backup")

    if os.path.exists(backup_dir):
        print(f"Backup directory already exists: {backup_dir}")
        response = input("Do you want to overwrite? (y/n): ")
        if response.lower() != 'y':
            print("Aborting...")
            return False
        shutil.rmtree(backup_dir)

    os.makedirs(backup_dir, exist_ok=True)

    old_files = ['fjsp_all.json', 'fjsp_train.json', 'fjsp_test.json']
    for filename in old_files:
        src = os.path.join(data_dir, filename)
        dst = os.path.join(backup_dir, filename)
        if os.path.exists(src):
            shutil.copy2(src, dst)
            print(f"Backed up: {filename}")

    print(f"Old datasets backed up to: {backup_dir}")
    return True


def load_all_data(data_dir):
    """Load all data from fjsp_all.json."""
    all_file = os.path.join(data_dir, 'fjsp_all.json')

    if not os.path.exists(all_file):
        print(f"Error: {all_file} not found!")
        return None

    with open(all_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    print(f"Loaded {len(data)} samples from {all_file}")
    return data


def check_sample_feasibility(sample):
    """Check if a sample is feasible."""
    # Extract schedule from output
    schedule_dict = extract_json_from_text(sample['output'])

    if schedule_dict is None:
        return False, "Failed to parse JSON from output"

    # Parse problem instance
    processing_times, ops_per_job = parse_problem_instance(sample['input'])

    if processing_times is None or ops_per_job is None:
        return False, "Failed to parse problem instance"

    # Convert schedule format from dict to list
    schedule_list = []
    for job_key, operations in schedule_dict.items():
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

    return feasible, reason


def filter_feasible_samples(data):
    """Filter out infeasible samples."""
    feasible_samples = []
    infeasible_count = 0

    print("\nChecking feasibility of samples...")
    for i, sample in enumerate(data):
        feasible, reason = check_sample_feasibility(sample)

        if feasible:
            # Remove feasibility and error_reason fields if they exist
            clean_sample = {
                "grouping": sample["grouping"],
                "instruction": sample["instruction"],
                "input": sample["input"],
                "output": sample["output"]
            }
            feasible_samples.append(clean_sample)
        else:
            infeasible_count += 1
            if (infeasible_count <= 5):  # Print first 5 infeasible samples
                print(f"  Sample {i} INFEASIBLE: {reason}")
            elif infeasible_count == 6:
                print(f"  ... (and more infeasible samples)")

        if (i + 1) % 1000 == 0:
            print(f"  Processed {i + 1}/{len(data)} samples...")

    print(f"\nFeasible samples: {len(feasible_samples)}")
    print(f"Infeasible samples: {infeasible_count}")
    print(f"Feasibility rate: {len(feasible_samples) / len(data) * 100:.2f}%")

    return feasible_samples


def split_train_test(data, test_ratio=0.1, random_seed=42):
    """Split data into train and test sets."""
    import random

    random.seed(random_seed)
    shuffled = data.copy()
    random.shuffle(shuffled)

    split_idx = int(len(shuffled) * (1 - test_ratio))
    train_data = shuffled[:split_idx]
    test_data = shuffled[split_idx:]

    print(f"\nTrain set size: {len(train_data)} ({len(train_data)/len(data)*100:.1f}%)")
    print(f"Test set size: {len(test_data)} ({len(test_data)/len(data)*100:.1f}%)")

    return train_data, test_data


def save_datasets(data_dir, train_data, test_data, all_data):
    """Save the new datasets."""
    # Save all feasible data
    all_file = os.path.join(data_dir, 'fjsp_all.json')
    with open(all_file, 'w', encoding='utf-8') as f:
        json.dump(all_data, f, ensure_ascii=False, indent=2)
    print(f"\nSaved {len(all_data)} samples to {all_file}")

    # Save train data
    train_file = os.path.join(data_dir, 'fjsp_train.json')
    with open(train_file, 'w', encoding='utf-8') as f:
        json.dump(train_data, f, ensure_ascii=False, indent=2)
    print(f"Saved {len(train_data)} samples to {train_file}")

    # Save test data
    test_file = os.path.join(data_dir, 'fjsp_test.json')
    with open(test_file, 'w', encoding='utf-8') as f:
        json.dump(test_data, f, ensure_ascii=False, indent=2)
    print(f"Saved {len(test_data)} samples to {test_file}")


def main():
    """Main function."""
    data_dir = os.path.join(os.path.dirname(__file__), 'data', 'fjsp')

    print("=" * 80)
    print("FJSP DATASET REGENERATION")
    print("=" * 80)

    # Step 1: Backup old datasets
    print("\nStep 1: Backing up old datasets...")
    if not backup_old_datasets(data_dir):
        return

    # Step 2: Load all data
    print("\nStep 2: Loading data...")
    all_data = load_all_data(data_dir)
    if all_data is None:
        return

    # Step 3: Filter feasible samples
    print("\nStep 3: Filtering feasible samples...")
    feasible_samples = filter_feasible_samples(all_data)

    if len(feasible_samples) == 0:
        print("\nError: No feasible samples found!")
        return

    # Step 4: Split into train and test
    print("\nStep 4: Splitting into train/test (9:1)...")
    train_data, test_data = split_train_test(feasible_samples, test_ratio=0.1)

    # Step 5: Save new datasets
    print("\nStep 5: Saving new datasets...")
    save_datasets(data_dir, train_data, test_data, feasible_samples)

    print("\n" + "=" * 80)
    print("DATASET REGENERATION COMPLETED")
    print("=" * 80)
    print(f"Old datasets backed up to: {os.path.join(data_dir, 'old_backup')}")
    print(f"New feasible samples: {len(feasible_samples)}")
    print(f"New train samples: {len(train_data)}")
    print(f"New test samples: {len(test_data)}")
    print("=" * 80)


if __name__ == "__main__":
    main()
