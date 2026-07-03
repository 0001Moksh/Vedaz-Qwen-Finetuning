
## Hosting Qwen2.5-3B with vLLM for Production

This document outlines the steps to host the fine-tuned Qwen2.5-3B model using vLLM on a Virtual Private Server (VPS) with a GPU. vLLM is an open-source library for fast LLM inference, known for its high throughput and low latency.

### VPS Requirements
To run Qwen2.5-3B efficiently, you will need a VPS with a capable NVIDIA GPU. For a 3B parameter model, a GPU with at least 8GB to 16GB of VRAM is recommended. Examples include:
- **NVIDIA A10G** (24GB VRAM)
- **NVIDIA L4** (24GB VRAM)
- **NVIDIA T4** (16GB VRAM) - minimum recommended for comfortable operation.

Additionally, ensure your VPS has:
- **CPU**: 4-8 cores (e.g., Intel Xeon or AMD EPYC)
- **RAM**: At least 32GB to accommodate model loading and operating system processes.
- **Storage**: 100GB+ SSD for the OS, model weights, and dependencies.
- **Operating System**: Ubuntu 20.04+ (LTS versions are preferred for stability).

### Step 1: Installing NVIDIA Drivers
First, you need to install the appropriate NVIDIA drivers for your GPU. Connect to your VPS via SSH.

```bash
sudo apt update
sudo apt upgrade -y

sudo apt install build-essential dkms -y

# Find recommended driver (example for Ubuntu)
ubuntu-drivers devices

# Install the recommended driver (replace NNN with the suggested version, e.g., 535)
sudo apt install nvidia-driver-NNN -y

# Reboot after driver installation
sudo reboot
```

After rebooting, verify the installation:
```bash
nvidia-smi
```
You should see details about your GPU and driver version.

### Step 2: Installing CUDA Toolkit
vLLM requires CUDA to leverage the GPU for inference. Install the CUDA Toolkit matching your driver version (or a compatible one). It's often easier to use `apt` for installation.

```bash
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-ubuntu2204.pin
sudo mv cuda-ubuntu2204.pin /etc/apt/preferences.d/cuda-repository-pin-600
wget https://developer.download.nvidia.com/compute/cuda/12.2.2/local_installers/cuda-repo-ubuntu2204-12-2-local_12.2.2-1_amd64.deb
sudo dpkg -i cuda-repo-ubuntu2204-12-2-local_12.2.2-1_amd64.deb
sudo cp /var/cuda-repo-ubuntu2204-12-2-local/cuda-*-keyring.gpg /usr/share/keyrings/
sudo apt update
sudo apt install cuda -y
```

Verify CUDA installation:
```bash
nvcc --version
```

Set environment variables (add to `~/.bashrc`):
```bash
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
source ~/.bashrc
```

### Step 3: Installing Python and Creating a Virtual Environment
Ensure you have Python 3.9+ installed. It's best practice to use a virtual environment.

```bash
sudo apt install python3.10 python3.10-venv -y

python3.10 -m venv venv_vllm
source venv_vllm/bin/activate
```

### Step 4: Installing vLLM
Install vLLM within your activated virtual environment. Make sure to install the version with CUDA support.

```bash
pip install vllm
```

### Step 5: Preparing the Model for vLLM
vLLM expects models in a specific format compatible with Hugging Face Transformers. Since `unsloth` applies LoRA adapters, you need to merge them into the base model first.

**On your local machine (or Colab) before deploying:**
```python
from unsloth import FastLanguageModel
import torch

# Load the fine-tuned model with adapters
model, tokenizer = FastLanguageModel.from_pretrained(
    "/content/drive/MyDrive/Colab Notebooks/Vedaz/model", # Path to your fine-tuned model
    max_seq_length=2048,
    load_in_4bit=True, # Load in 4-bit for initial loading, then merge
)

# Merge LoRA adapters to the base model
# This creates a full model that can be saved and loaded directly by vLLM
model = model.merge_and_unload()

# Save the merged model and tokenizer
output_dir = "./merged_model"
model.save_pretrained(output_dir, safe_serialization=True)
tokenizer.save_pretrained(output_dir)

print(f"Merged model saved to {output_dir}")
```

Transfer the `merged_model` directory (which contains `config.json`, `pytorch_model.bin`, `tokenizer.json`, etc.) to your VPS. You can use `scp` or `rsync`.

```bash
# Example using scp from your local machine
scp -r ./merged_model user@your_vps_ip:/home/user/vedaz_qwen_model
```

### Step 6: Serving the Model with vLLM
On your VPS, activate your virtual environment and run the vLLM server.

```bash
source venv_vllm/bin/activate

python -m vllm.entrypoints.api_server     --model /home/user/vedaz_qwen_model     --tokenizer unsloth/Qwen2.5-3B-Instruct     --tensor-parallel-size 1     --port 8000     --host 0.0.0.0
```

- `--model`: Path to your merged model directory on the VPS.
- `--tokenizer`: It's often best to specify the original base tokenizer to avoid any discrepancies, especially if you didn't save the tokenizer with special tokens from unsloth directly.
- `--tensor-parallel-size`: Number of GPUs to use. Set to `1` for a single GPU setup.
- `--port`: The port on which the API server will listen.
- `--host`: `0.0.0.0` allows connections from any IP address (be careful with firewall settings).

The server will start loading the model and then listen for requests.

### Step 7: OpenAI-Compatible API
vLLM exposes an OpenAI-compatible API, allowing you to use standard OpenAI client libraries or `curl` commands to interact with your model.

### Step 8: Example cURL Request
Once the vLLM server is running, you can send requests. Replace `your_vps_ip` with the actual IP address of your VPS.

```bash
curl -X POST "http://your_vps_ip:8000/v1/chat/completions"      -H "Content-Type: application/json"      -d '{ 
           "model": "vedaz_qwen_model", 
           "messages": [ 
             {"role": "system", "content": "You are Vedaz AI, an expert Vedic astrologer. Always answer in natural Hindi. Be empathetic. Never repeat sentences. Never generate lists unless asked. Ask for birth date, birth time and birthplace before kundli analysis. Never guarantee future. Give short responses (80-120 words)."},
             {"role": "user", "content": "मेरी नौकरी कब लगेगी?"}
           ],
           "temperature": 0.6,
           "max_tokens": 256
         }'
```

### Production Deployment Tips
- **Reverse Proxy (Nginx/Caddy)**: Use a reverse proxy (like Nginx or Caddy) in front of your vLLM server for SSL termination, load balancing (if using multiple vLLM instances), and request routing. This is crucial for security and performance.
- **Process Manager (Supervisor/Systemd)**: Use a process manager (e.g., `systemd` service or `Supervisor`) to ensure your vLLM server automatically starts on boot and restarts if it crashes.
- **Firewall (UFW/Security Groups)**: Configure your VPS firewall (e.g., `ufw`) or cloud provider's security groups to only allow necessary incoming traffic (e.g., ports 80/443 for web traffic, or specific IP ranges for direct API access).
- **Monitoring**: Set up monitoring for GPU utilization, memory usage, and API request latency to ensure optimal performance and detect issues early.
- **Logging**: Implement robust logging for your vLLM server to track requests, responses, and any errors.
- **Authentication/Authorization**: If your API is publicly accessible, implement authentication and authorization mechanisms (e.g., API keys) to control access.
- **Containerization (Docker)**: For more portable and reproducible deployments, consider containerizing your application using Docker. This encapsulates all dependencies and simplifies deployment across different environments.

