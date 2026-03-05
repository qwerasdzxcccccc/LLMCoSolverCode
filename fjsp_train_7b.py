import argparse
import torch
import wandb
from unsloth import FastLanguageModel, is_bfloat16_supported
from datasets import load_dataset
from trl import SFTTrainer, DataCollatorForCompletionOnlyLM
from transformers import TrainingArguments, TrainerCallback, DataCollatorForLanguageModeling
import re
from utils import *
import os
import ast
#os.environ["UNSLOTH_RETURN_LOGITS"] = "1"
from utils import calculate_total_distance, compute_euclidean_distance_matrix, calculate_pfsp_makespan
import warnings
import numpy as np

class SafeDataCollatorForCompletionOnlyLM(DataCollatorForLanguageModeling):
    """
    A safer version of DataCollatorForCompletionOnlyLM that handles cases where
    the response template is not found in the input.
   """
    def __init__(self, response_template, tokenizer, mlm=False, fallback_strategy="last_portion"):
        super().__init__(tokenizer=tokenizer, mlm=mlm)
        self.response_template = response_template
        self.tokenizer = tokenizer
        
        # Tokenize the template once to improve efficiency
        self.response_template_ids = tokenizer.encode(response_template, add_special_tokens=False)
        self.fallback_strategy = fallback_strategy
        
    def torch_call(self, examples):
        batch = super().torch_call(examples)
        
        # Process each example in the batch
        for i in range(len(batch["input_ids"])):
            input_ids = batch["input_ids"][i].tolist()
            
            # Try to find the template in the input
            template_found = False
            for idx in range(len(input_ids) - len(self.response_template_ids) + 1):
                if input_ids[idx:idx+len(self.response_template_ids)] == self.response_template_ids:
                    template_found = True
                    # Adjust labels to only include tokens after the template
                    response_start_idx = idx + len(self.response_template_ids)
                    batch["labels"][i, :response_start_idx] = -100
                    break
            
            # Handle case where template is not found
            if not template_found:
                warnings.warn(f"Response template not found in example {i}")
                
                if self.fallback_strategy == "last_portion":
                    # Use the last 10% of tokens for loss computation
                    seq_length = len(input_ids)
                    start_pos = int(0.9 * seq_length)
                    # Only compute loss on the last portion
                    batch["labels"][i, :start_pos] = -100
                    # Keep labels for the remaining portion
                
                elif self.fallback_strategy == "full_example":
                    # Use the entire example as-is (fallback to regular LM training)
                    pass  # Labels are already set to input_ids by the parent collator
                
                elif self.fallback_strategy == "skip":
                    # Skip this example completely by setting all labels to -100
                    batch["labels"][i, :] = -100
        
        return batch

def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Trainer for solving FJSP (Flexible Job Shop Scheduling Problem)')

    # Model and data parameters
    parser.add_argument('--max_seq_length', type=int, default=20000, help='Maximum sequence length')
    parser.add_argument('--dtype', type=str, default='bfloat16', choices=['bfloat16', 'float16'],
                        help='Data type (bfloat16 or float16)')
    parser.add_argument('--load_in_4bit', action='store_true', default=False,
                        help='Use 4-bit quantization to reduce memory usage')
    # Model name
    parser.add_argument('--model_name', type=str, default='unsloth/Qwen2.5-7B', help='Model name')

    # LoRA hyperparameters
    parser.add_argument('--lora_r', type=int, default=64, help='Rank of the LoRA decomposition')
    parser.add_argument('--lora_alpha', type=int, default=64, help='Scaling factor for LoRA updates')
    parser.add_argument('--bias', type=str, default='lora_only', choices=['none', 'all', 'lora_only'], help='Bias type')

    # Additional configurations
    parser.add_argument('--use_gradient_checkpointing', type=str, default='unsloth', help='Use gradient checkpointing')
    parser.add_argument('--random_state', type=int, default=42, help='Random state for reproducibility')
    parser.add_argument('--use_rslora', action='store_true', default=False, help='Use RSLoRA')
    parser.add_argument('--loftq_config', type=str, default=None, help='LoFT-Q configuration')

    # Training hyperparameters
    parser.add_argument('--per_device_train_batch_size', type=int, default=4,
                        help='Batch size per device during training')
    parser.add_argument('--gradient_accumulation_steps', type=int, default=4,
                        help='Number of gradient accumulation steps')
    parser.add_argument('--warmup_steps', type=int, default=20, help='Number of warmup steps')
    parser.add_argument('--num_train_epochs', type=int, default=1, help='Number of training epochs')
    parser.add_argument('--learning_rate', type=float, default=2e-4, help='Learning rate')
    parser.add_argument('--logging_steps', type=int, default=1, help='Logging steps')
    parser.add_argument('--optim', type=str, default='adamw_8bit', help='Optimizer')
    parser.add_argument('--weight_decay', type=float, default=0.01, help='Weight decay')
    parser.add_argument('--lr_scheduler_type', type=str, default='linear', help='Learning rate scheduler type')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--save_total_limit', type=int, default=50, help='Total save limit for model checkpoints')
    parser.add_argument('--save_step', type=int, default=5000, help='Steps interval to save model checkpoints')
    parser.add_argument('--per_device_eval_batch_size', type=int, default=4,
                        help='Batch size per device during evaluation')
    parser.add_argument('--train_lm_head', action='store_true', default=False,
                        help='Whether to train the language model head or not')
    parser.add_argument('--train_embed_tokens', action='store_true', default=False,
                        help='Whether to train the embed_tokens or not')

    # Output and evaluation
    parser.add_argument('--output_dir', type=str, default=None, help='Output directory name')
    parser.add_argument('--eval_steps', type=int, default=1000, help='Steps interval to evaluate the model')

    args = parser.parse_args()

    return args


def get_dataset(tokenizer):
    # Define the Alpaca-style prompt template
    alpaca_prompt = """Below is an instruction describing a combinatorial optimization problem. It is paired with an input that provides the data of the instance. 
    Your task is to produce a feasible solution that optimizes (minimizes or maximizes) the given objective.

    ### Instruction:{}

    ### Input:{}

    ### Response:{}"""
    EOS_TOKEN = tokenizer.eos_token

    def formatting_prompts_func(examples):
        instructions = examples["instruction"]
        inputs = examples["input"]
        outputs = examples["output"]
        texts = []
        for instruction, input_text, output in zip(instructions, inputs, outputs):
            text = alpaca_prompt.format(instruction, input_text, output) + EOS_TOKEN
            texts.append(text)
        return {"text": texts}

    # =========================
    # Load and Prepare Dataset
    # =========================
    # Load dataset from local JSON files
    import json
    from datasets import Dataset
    
    train_file = "./data/fjsp/fjsp_train.json"
    test_file = "./data/fjsp/fjsp_test.json"
    
    print(f"Loading training data from: {train_file}")
    with open(train_file, 'r', encoding='utf-8') as f:
        train_data = json.load(f)
    
    print(f"Loading test data from: {test_file}")
    with open(test_file, 'r', encoding='utf-8') as f:
        test_data = json.load(f)
    
    # Convert to HuggingFace Dataset format
    train_dataset = Dataset.from_list(train_data)
    eval_dataset = Dataset.from_list(test_data)
    
    # Format datasets
    train_dataset = train_dataset.map(formatting_prompts_func, batched=True)
    eval_dataset = eval_dataset.map(formatting_prompts_func, batched=True)

    instances = None  # Will be loaded separately if needed
    print("Train dataset size:", len(train_dataset))
    print("Eval dataset size:", len(eval_dataset))
    print("Sample training data:", train_dataset[0])

    return train_dataset, eval_dataset, instances


def compute_metric_fjsp(predictions, labels, instances, problem):
    """
    Compute custom feasibility and optimality gap metrics for FJSP (Flexible Job Shop Scheduling Problem).

    :param predictions: A list of full decoded strings (including prompt + response).
    :param labels: A list of reference/label strings (including prompt + gold solution).
    :param instances: The raw instances data for each example.
    :param problem: "fjsp"
    :return: (feasibility_rate, mean_optimality_gap, std_gap).
    """
    gaps = []
    infeasibility = 0

    for i, prediction_full_text in enumerate(predictions):
        # Extract just the solution part from predicted text
        prediction_solution = extract_predicted_solution(prediction_full_text)

        # Extract the solution part from the gold/label text
        label_solution = extract_predicted_solution(labels[i])
        
        if problem == "fjsp":
            # Parse the predicted schedule from the response
            # Expected format: "Schedule: [(job_id, machine_id, operation_id), ...]" or similar
            pred_match = re.search(r"Schedule:\s*\[([^\]]+)\]", prediction_solution, re.DOTALL)
            if not pred_match:
                # Try alternative formats
                pred_match = re.search(r"Response:\s*\[([^\]]+)\]", prediction_solution, re.DOTALL)
            
            if not pred_match:
                infeasibility += 1
                continue

            # Parse the schedule
            try:
                schedule_str = pred_match.group(1).strip()
                # Parse the schedule format based on the actual data structure
                # This is a placeholder - adjust based on actual FJSP solution format
                predicted_schedule = ast.literal_eval(f'[{schedule_str}]')
            except (SyntaxError, ValueError):
                infeasibility += 1
                continue

            # Parse the reference (gold) objective from label
            label_obj_match = re.search(r"Objective:\s*([\d.]+)", label_solution)
            if not label_obj_match:
                # Try alternative objective format
                label_obj_match = re.search(r"Makespan:\s*([\d.]+)", label_solution)
            
            if not label_obj_match:
                infeasibility += 1
                continue
            
            optimal_makespan = float(label_obj_match.group(1))

            # Calculate the predicted makespan
            # This is a placeholder - implement actual FJSP makespan calculation
            # based on the schedule format and problem instance
            predicted_makespan = optimal_makespan  # Placeholder
            
            # Calculate optimality gap
            gap = (predicted_makespan - optimal_makespan) / optimal_makespan
            gaps.append(gap)

        else:
            raise NotImplementedError(f"Problem {problem} is not implemented!")

    # After looping over all predictions, compute feasibility and gap
    feasibility_rate = 1 - (infeasibility / len(predictions))
    if len(gaps) == 0:
        mean_gap = float('inf')
        std_gap = 0.0
    else:
        mean_gap = sum(gaps) / len(gaps)
        std_gap = np.std(gaps) if len(gaps) > 1 else 0.0

    return feasibility_rate, mean_gap, std_gap


def generate_and_compute_metrics(model, tokenizer, eval_dataset, instances, problem):
    """
    1) Generate predictions from the model on the entire eval_dataset.
    2) Decode predictions and references.
    3) Compute custom metrics via compute_metric_fjsp().
    4) Return a dict of metrics.
    """

    # We'll store predictions and labels to feed into compute_metric_fjsp
    all_preds = []
    all_labels = []

    # NOTE: For large datasets, consider sampling or doing batch inference to avoid OOM.
    for example_idx in range(len(eval_dataset)):
        sample_text = eval_dataset[example_idx]["text"]

        # -----------------------------------------------------------------
        # 1) Generate a prediction
        # -----------------------------------------------------------------
        # Convert to tokens
        input_ids = tokenizer(sample_text, return_tensors="pt")["input_ids"].to(model.device)

        # Generate. Customize parameters as needed (max_new_tokens, etc.).
        gen_tokens = model.generate(
            input_ids=input_ids,
            max_new_tokens=30000,
            do_sample=False
        )
        # Convert tokens to text
        gen_text = tokenizer.decode(gen_tokens[0], skip_special_tokens=True)

        # We'll treat the original example["text"] as the 'label' text
        label_text = sample_text

        all_preds.append(gen_text)
        all_labels.append(label_text)

    # -----------------------------------------------------------------
    # 2) Compute your custom feasibility & gap metrics
    # -----------------------------------------------------------------
    feasibility_rate, mean_gap, std_gap = compute_metric_fjsp(
        all_preds,
        all_labels,
        instances,
        problem
    )

    # Return the results as a dict
    return {
        "feasibility_rate": feasibility_rate,
        "optimality_gap": mean_gap,
        "std_gap": std_gap,
    }


class WandbEvalCallback(TrainerCallback):
    """
    A custom callback to run evaluation via model.generate
    and then log metrics to W&B at a given interval.
    """
    def __init__(self, model, tokenizer, eval_dataset, instances, problem, eval_steps):
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer
        self.eval_dataset = eval_dataset
        self.instances = instances
        self.problem = problem
        self.eval_steps = eval_steps

    def on_step_end(self, args, state, control, **kwargs):
        """
        Hook that is called at the end of each training step.
        We'll run our custom evaluation if `state.global_step` is at
        an evaluation interval, and is not 0.
        """
        if state.global_step > 0 and (state.global_step % self.eval_steps == 0):
            metrics = generate_and_compute_metrics(
                model=self.model,
                tokenizer=self.tokenizer,
                eval_dataset=self.eval_dataset,
                instances=self.instances,
                problem=self.problem
            )
            # Log to W&B
            wandb.log({**metrics, "step": state.global_step})


def train_model(args):
    if args.output_dir is None:
        dir_out = (f"output_alpha{args.lora_alpha}_r{args.lora_r}_"
                   f"fjsp_"
                   f"train_embed_tok_{args.train_embed_tokens}_"
                   f"seq{args.max_seq_length}_"
                   f"b{args.per_device_train_batch_size}_"
                   f"ep{args.num_train_epochs}")
    else:
        dir_out = args.output_dir

    # =========================
    # Initialize WandB
    # =========================
    wandb.init(
        project=args.model_name.split('/')[1] + "_fjsp_solver",
        name=dir_out,
    )

    dtype = torch.bfloat16 if args.dtype == 'bfloat16' else torch.float16
    problem = "fjsp"

    # Load the pre-trained model and tokenizer
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model_name,
        max_seq_length=args.max_seq_length,
        dtype=dtype,
        load_in_4bit=args.load_in_4bit,
        # cache_dir="/gpfs/work4/0/prjs0685/cache"
    )

    # Setup LoRA / PEFT
    target_modules = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ]
    if args.train_lm_head:
        target_modules.append('lm_head')
    if args.train_embed_tokens:
        target_modules.append('embed_tokens')

    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_r,
        target_modules=target_modules,
        lora_alpha=args.lora_alpha,
        bias=args.bias,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
        random_state=args.random_state,
        use_rslora=args.use_rslora,
        loftq_config=args.loftq_config
    )
    

    collator = SafeDataCollatorForCompletionOnlyLM(
        response_template=" ### Response:",  # Note: leading space to match tokenizer behavior in context
        tokenizer=tokenizer,
        fallback_strategy="full_example"  # Options: "last_portion", "full_example", "skip"
    )
    
    # Get data
    train_dataset, eval_dataset, instances = get_dataset(tokenizer)

    # =========================
    # Create the Trainer
    # =========================
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        dataset_text_field="text",
        max_seq_length=args.max_seq_length,
        dataset_num_proc=16,
        packing=False,
        data_collator=collator,
        args=TrainingArguments(
            per_device_train_batch_size=args.per_device_train_batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            warmup_steps=args.warmup_steps,
            num_train_epochs=args.num_train_epochs,
            learning_rate=args.learning_rate,
            bf16=is_bfloat16_supported(),
            logging_steps=args.logging_steps,
            optim=args.optim,
            weight_decay=args.weight_decay,
            lr_scheduler_type=args.lr_scheduler_type,
            seed=args.seed,
            output_dir=dir_out,
            report_to="wandb",
            evaluation_strategy="no",
            metric_for_best_model="eval_loss",
            save_total_limit=args.save_total_limit,
            save_steps=args.save_step,
        ),
    )

    # =========================
    # Add evaluation callback
    # =========================
    trainer.add_callback(
        WandbEvalCallback(
            model=model,
            tokenizer=tokenizer,
            eval_dataset=eval_dataset,
            instances=instances,
            problem=problem,
            eval_steps=args.eval_steps
        )
    )

    # =========================
    # Train
    # =========================
    trainer.train(resume_from_checkpoint=False)

    return trainer


if __name__ == "__main__":
    args = parse_args()
    train_model(args)