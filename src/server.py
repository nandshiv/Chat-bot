import os
import json
import sys
import subprocess
from typing import List, Optional
from pydantic import BaseModel
from fastapi import FastAPI, BackgroundTasks, HTTPException
from fastapi.middleware.cors import CORSMiddleware

# Initialize FastAPI App
app = FastAPI(title="RCOEM ChatBot Backend")

# Enable CORS for frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # Allow all origins for local development
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configuration paths
DATA_DIR = "data"
DATASET_PATH = os.path.join(DATA_DIR, "rcoem_qa.json")
PROGRESS_PATH = os.path.join(DATA_DIR, "training_progress.json")
MODEL_DIR = "model/rcoem_chatbot"

# Ensure data directory exists
os.makedirs(DATA_DIR, exist_ok=True)

# Global variables for model lazy loading
model = None
tokenizer = None
current_training_process = None

class QAPair(BaseModel):
    instruction: str
    response: str

class TrainRequest(BaseModel):
    epochs: int = 5
    learning_rate: float = 5e-5
    batch_size: int = 2
    model_name: str = "distilgpt2"

class ChatRequest(BaseModel):
    message: str

def load_local_model():
    """
    Lazy loads the fine-tuned model and tokenizer from the model directory.
    If the model doesn't exist, returns None.
    """
    global model, tokenizer
    if os.path.exists(MODEL_DIR):
        try:
            # Import torch and transformers here to speed up startup
            import torch
            from transformers import AutoTokenizer, AutoModelForCausalLM
            
            print(f"Loading fine-tuned model from {MODEL_DIR}...")
            tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            tokenizer.padding_side = "right"
            
            model = AutoModelForCausalLM.from_pretrained(MODEL_DIR)
            model.eval()
            print("Model loaded successfully!")
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            return False
    return False

def run_training_subprocess(epochs: int, lr: float, batch_size: int, model_name: str):
    """
    Runs the fine_tune.py script as a subprocess.
    """
    global current_training_process
    try:
        # Construct the command
        cmd = [
            sys.executable,
            "src/fine_tune.py",
            "--data_path", DATASET_PATH,
            "--model_name", model_name,
            "--output_dir", MODEL_DIR,
            "--progress_file", PROGRESS_PATH,
            "--epochs", str(epochs),
            "--lr", str(lr),
            "--batch_size", str(batch_size)
        ]
        print(f"Launching training command: {' '.join(cmd)}")
        
        # Reset progress file to starting
        os.makedirs(DATA_DIR, exist_ok=True)
        with open(PROGRESS_PATH, "w") as f:
            json.dump({
                "status": "starting",
                "epoch": 0,
                "step": 0,
                "loss": 0.0,
                "total_steps": 0
            }, f, indent=2)
            
        log_file_path = os.path.join(DATA_DIR, "training.log")
        log_file = open(log_file_path, "w", encoding="utf-8")
        current_training_process = subprocess.Popen(
            cmd,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True
        )
        
        # We read the output in a non-blocking way in logs, but keep process handle
        # For simplicity, we let the process run. The script itself updates the progress JSON.
    except Exception as e:
        print(f"Failed to start training subprocess: {e}")
        with open(PROGRESS_PATH, "w") as f:
            json.dump({
                "status": "failed",
                "epoch": 0,
                "step": 0,
                "loss": 0.0,
                "total_steps": 0,
                "error": str(e)
            }, f, indent=2)

@app.get("/")
def read_root():
    return {"message": "RCOEM ChatBot Fine-Tuning Backend running!"}

@app.get("/api/dataset")
def get_dataset():
    """
    Returns the current training dataset of Q&A pairs.
    """
    if not os.path.exists(DATASET_PATH):
        return []
    try:
        with open(DATASET_PATH, "r") as f:
            data = json.load(f)
        return data
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error reading dataset: {str(e)}")

@app.post("/api/dataset")
def update_dataset(qa_list: List[QAPair]):
    """
    Overwrites or updates the entire dataset.
    """
    try:
        data_to_save = [item.dict() for item in qa_list]
        with open(DATASET_PATH, "w") as f:
            json.dump(data_to_save, f, indent=2)
        return {"status": "success", "count": len(data_to_save)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error saving dataset: {str(e)}")

@app.post("/api/dataset/add")
def add_qa_pair(pair: QAPair):
    """
    Appends a new Q&A pair to the dataset.
    """
    try:
        dataset = []
        if os.path.exists(DATASET_PATH):
            with open(DATASET_PATH, "r") as f:
                dataset = json.load(f)
                
        dataset.append(pair.dict())
        
        with open(DATASET_PATH, "w") as f:
            json.dump(dataset, f, indent=2)
            
        return {"status": "success", "pair": pair}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error adding to dataset: {str(e)}")

@app.delete("/api/dataset/{index}")
def delete_qa_pair(index: int):
    """
    Deletes a Q&A pair by index.
    """
    try:
        if not os.path.exists(DATASET_PATH):
            raise HTTPException(status_code=404, detail="Dataset file not found")
            
        with open(DATASET_PATH, "r") as f:
            dataset = json.load(f)
            
        if index < 0 or index >= len(dataset):
            raise HTTPException(status_code=400, detail="Invalid index")
            
        deleted = dataset.pop(index)
        
        with open(DATASET_PATH, "w") as f:
            json.dump(dataset, f, indent=2)
            
        return {"status": "success", "deleted": deleted}
    except Exception as e:
        if isinstance(e, HTTPException):
            raise e
        raise HTTPException(status_code=500, detail=f"Error deleting pair: {str(e)}")

@app.post("/api/train")
def train_model(req: TrainRequest, background_tasks: BackgroundTasks):
    """
    Triggers the fine-tuning process asynchronously in the background.
    """
    global current_training_process
    
    # Check if already training
    status = get_training_status()
    if status.get("status") in ["starting", "training"]:
        return {"status": "already_running", "message": "Training is already in progress"}
        
    # Start the process
    background_tasks.add_task(
        run_training_subprocess,
        epochs=req.epochs,
        lr=req.learning_rate,
        batch_size=req.batch_size,
        model_name=req.model_name
    )
    
    return {"status": "started", "message": "Training job launched in background"}

@app.get("/api/train/status")
def get_training_status():
    """
    Returns the status and loss metrics of the active training run.
    """
    global current_training_process
    
    # If the process completed or failed, we check if it is still alive
    p_status = "idle"
    if current_training_process is not None:
        poll = current_training_process.poll()
        if poll is None:
            p_status = "running"
        else:
            # Process finished. Reset the handle
            current_training_process = None
            p_status = "finished"
            
    # Read from progress log
    if not os.path.exists(PROGRESS_PATH):
        return {"status": "idle", "model_trained": os.path.exists(MODEL_DIR)}
        
    try:
        with open(PROGRESS_PATH, "r") as f:
            progress = json.load(f)
            
        # Override to idle if progress file says running/starting but no active subprocess is tracked
        if progress.get("status") in ["starting", "training"] and current_training_process is None:
            progress["status"] = "idle"

        # Add additional information
        progress["model_trained"] = os.path.exists(MODEL_DIR)
        
        # If the file says completed, but we haven't loaded the model yet, force refresh model on next query
        if progress.get("status") == "completed":
            # Force reload the model for the next chat
            global model
            model = None
            
        return progress
    except Exception as e:
        return {"status": "error", "message": str(e), "model_trained": os.path.exists(MODEL_DIR)}

@app.post("/api/chat")
def chat_response(req: ChatRequest):
    """
    Generates text using the fine-tuned LLM.
    If the model is not trained yet, returns a informative system message.
    """
    global model, tokenizer
    
    # Try to load model if not loaded
    if model is None:
        loaded = load_local_model()
        if not loaded:
            # Explain to the user that they need to train it first, but give a friendly rule-based response
            # based on the dataset to keep it interactive.
            msg_lower = req.message.lower()
            
            # Simple rule-based mock answers for interactive testing before fine-tuning
            dataset_pairs = []
            if os.path.exists(DATASET_PATH):
                try:
                    with open(DATASET_PATH, "r") as f:
                        dataset_pairs = json.load(f)
                except:
                    pass
            
            # Look for keyword match in dataset
            for pair in dataset_pairs:
                if any(word in msg_lower for word in pair['instruction'].lower().split() if len(word) > 3):
                    return {
                        "response": f"[Rule-Based Offline Mode] {pair['response']}\n\n*Note: The LLM model is not trained yet. Go to the 'Model & Training' tab and click 'Start Fine-Tuning' to train the actual neural network!*",
                        "is_trained": False
                    }
                    
            return {
                "response": "Hello! I am the RCOEM ChatBot. Currently, the custom AI text generation model has not been fine-tuned. Please go to the 'Model & Training' tab, select your configuration, and click 'Start Fine-Tuning'. Once training is complete, the neural network will be loaded to answer your questions!",
                "is_trained": False
            }
            
    # Perform inference with the fine-tuned model
    try:
        import torch
        
        # Construct the prompt exactly as it was formatted during training
        prompt = f"### Question: {req.message}\n### Answer:"
        
        # Tokenize prompt
        inputs = tokenizer(prompt, return_tensors="pt")
        
        # Generate text
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=100,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
                do_sample=True,
                top_k=40,
                top_p=0.85,
                temperature=0.7,
                repetition_penalty=1.2
            )
            
        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=False)
        print(f"Raw Generated Text: {generated_text}")
        
        # Extract the part after the answer marker
        answer_marker = "### Answer:"
        if answer_marker in generated_text:
            ans = generated_text.split(answer_marker)[1]
        else:
            ans = generated_text
            
        # Clean up any trailing markers or pad tokens
        ans = ans.replace(tokenizer.eos_token, "").strip()
        
        # If there are additional ### markers in the output (sometimes the model starts generating a new question)
        if "### Question:" in ans:
            ans = ans.split("### Question:")[0].strip()
            
        return {
            "response": ans,
            "is_trained": True
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
