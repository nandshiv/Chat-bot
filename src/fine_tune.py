import os
import json
import argparse
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    TrainerCallback,
    DataCollatorForLanguageModeling
)

class ProgressCallback(TrainerCallback):
    """
    Custom callback to log training progress to a JSON file
    so that the backend FastAPI server can read and display it in the UI.
    """
    def __init__(self, progress_file_path):
        self.progress_file_path = progress_file_path
        self.save_progress({
            "status": "starting",
            "epoch": 0,
            "step": 0,
            "loss": 0.0,
            "total_steps": 0
        })
        
    def save_progress(self, data):
        try:
            # Ensure directory exists
            os.makedirs(os.path.dirname(self.progress_file_path), exist_ok=True)
            with open(self.progress_file_path, "w") as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            print(f"Error saving progress to {self.progress_file_path}: {e}")

    def on_train_begin(self, args, state, control, **kwargs):
        self.save_progress({
            "status": "training",
            "epoch": 0,
            "step": 0,
            "loss": 0.0,
            "total_steps": state.max_steps
        })

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            loss = logs.get("loss", None)
            epoch = logs.get("epoch", 0.0)
            step = state.global_step
            
            # Read previous progress to keep loss if not in current logs
            prev_loss = 0.0
            if os.path.exists(self.progress_file_path):
                try:
                    with open(self.progress_file_path, "r") as f:
                        prev_data = json.load(f)
                        prev_loss = prev_data.get("loss", 0.0)
                except:
                    pass
            
            current_loss = round(loss, 4) if loss is not None else prev_loss
            self.save_progress({
                "status": "training",
                "epoch": round(epoch, 2),
                "step": step,
                "loss": current_loss,
                "total_steps": state.max_steps
            })

    def on_train_end(self, args, state, control, **kwargs):
        # We write 'completed' to indicate training is done
        self.save_progress({
            "status": "completed",
            "epoch": round(state.epoch, 2) if state.epoch else 0.0,
            "step": state.global_step,
            "loss": 0.0,
            "total_steps": state.max_steps
        })


def main():
    parser = argparse.ArgumentParser(description="Fine-tune a text generation model on RCOEM QA dataset.")
    parser.add_argument("--data_path", type=str, default="data/rcoem_qa.json", help="Path to the QA dataset JSON file")
    parser.add_argument("--model_name", type=str, default="distilgpt2", help="Pretrained model name/path")
    parser.add_argument("--output_dir", type=str, default="model/rcoem_chatbot", help="Directory to save fine-tuned model")
    parser.add_argument("--progress_file", type=str, default="data/training_progress.json", help="Path to write progress JSON")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=5e-5, help="Learning rate")
    parser.add_argument("--batch_size", type=int, default=2, help="Batch size per device")
    
    args = parser.parse_args()
    
    print(f"Loading dataset from {args.data_path}...")
    if not os.path.exists(args.data_path):
        raise FileNotFoundError(f"Dataset file not found: {args.data_path}")
        
    with open(args.data_path, "r") as f:
        qa_data = json.load(f)
        
    print(f"Loaded {len(qa_data)} QA pairs.")
    
    # Format data into training prompts
    # We use a structured format:
    # ### Question: {question}
    # ### Answer: {answer} <|endoftext|>
    formatted_data = []
    for item in qa_data:
        text = f"### Question: {item['instruction']}\n### Answer: {item['response']}"
        formatted_data.append({"text": text})
        
    dataset = Dataset.from_list(formatted_data)
    
    print(f"Initializing tokenizer and model for '{args.model_name}'...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    
    # Configure pad token for causal LMs that don't have one by default (like GPT-2)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    model = AutoModelForCausalLM.from_pretrained(args.model_name)
    
    # Resize token embeddings if we modified tokens (we didn't add new ones, so it's fine)
    # Configure padding side to left/right (right is standard for Causal LM fine-tuning)
    tokenizer.padding_side = "right"
    
    def tokenize_function(examples):
        # We append eos_token to each text so the model learns when to stop
        texts = [t + tokenizer.eos_token for t in examples["text"]]
        tokenized = tokenizer(
            texts,
            truncation=True,
            max_length=256,
            padding=False # Collator will handle padding dynamically
        )
        return tokenized
        
    print("Tokenizing dataset...")
    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=["text"],
        desc="Running tokenizer on dataset"
    )
    
    # Data collator for causal language modeling (automatically masks padded tokens, etc.)
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    
    print("Configuring Trainer...")
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=0.01,
        logging_steps=2,
        save_steps=200, # Only save final model, avoid intermediate large checkpoints
        save_total_limit=1,
        fp16=torch.cuda.is_available(), # Use FP16 if CUDA is available
        use_cpu=not torch.cuda.is_available(),
        report_to="none", # Disable logging to wandb/tensorboard
        logging_first_step=True
    )
    
    progress_callback = ProgressCallback(args.progress_file)
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        data_collator=data_collator,
        callbacks=[progress_callback]
    )
    
    print("Starting training loop...")
    try:
        trainer.train()
        
        print(f"Saving fine-tuned model and tokenizer to {args.output_dir}...")
        model.save_pretrained(args.output_dir)
        tokenizer.save_pretrained(args.output_dir)
        
        print("Training complete successfully!")
        
    except Exception as e:
        # Save error status
        progress_callback.save_progress({
            "status": "failed",
            "epoch": 0,
            "step": 0,
            "loss": 0.0,
            "total_steps": 0,
            "error": str(e)
        })
        print(f"Training failed: {e}")
        raise e

if __name__ == "__main__":
    main()
