
# Vedaz AI Astrologer: Fine-tuned Qwen2.5-3B

## Project Overview
This project demonstrates the fine-tuning of a large language model (LLM), Qwen2.5-3B-Instruct, using Unsloth and Low-Rank Adaptation (LoRA) for a specialized task: acting as an empathetic Vedic astrologer. The model is trained on a custom dataset of 55 human-like astrology conversations, designed to provide balanced, non-fatalistic guidance while prioritizing user safety.

## Objective
The primary objective of this project is to create an AI-powered Vedic astrologer that can engage in natural Hindi conversations, offer compassionate advice, avoid deterministic predictions, and provide practical guidance based on astrological principles. This project also showcases the end-to-end process from data preparation and model fine-tuning to deployment considerations.

## Project Structure

```
Vedaz/
│── README.md
│── requirements.txt
│
├── assets/
│   ├── conv_ss1.png
│   └── conv_ss2.png
│
├── dataset/
│   ├── Chat Data for assessment of applicants.json
│   └── a_clean.json
│
├── docs/
│   ├── hosting_qwen_vllm.md
│   └── training_conversations.md
│
├── model/
│   └── README.md
│
├── notebook/
│   └── qwen_finetune.ipynb
│
└── outputs/
    └── README.md
```

## Technologies Used
- **Base Model**: Qwen2.5-3B-Instruct (developed by Qwen team)
- **Fine-tuning Framework**: Unsloth (for efficient LoRA fine-tuning)
- **Parameter-Efficient Fine-Tuning (PEFT)**: LoRA (Low-Rank Adaptation) for adapting the pre-trained model to the specific task with minimal computational cost.
- **Libraries**: `transformers`, `trl`, `peft`, `accelerate`, `bitsandbytes`, `datasets`, `torch`
- **Development Environment**: Google Colab / Jupyter Notebooks

## Dataset Description
The model was fine-tuned on a proprietary dataset comprising 55 carefully crafted astrology conversations. Each conversation includes a `system` prompt defining the AI astrologer's persona and rules, followed by `user` and `assistant` turns. The dataset emphasizes empathetic responses, non-fatalistic guidance, and scenarios addressing emotional distress.

## Training Configuration
- **Fine-tuning Method**: LoRA
- **LoRA Rank (r)**: 32
- **LoRA Alpha**: 64
- **Target Modules**: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`
- **Max Sequence Length**: 2048
- **Packing**: Enabled for efficient sequence utilization
- **Number of Training Epochs**: 10
- **Per Device Train Batch Size**: 2
- **Gradient Accumulation Steps**: 4
- **Learning Rate**: 1e-4
- **Optimizer**: AdamW 8-bit
- **Scheduler**: Cosine learning rate decay with a small warmup
- **Mixed Precision**: FP16 enabled
- **Gradient Checkpointing**: Enabled for memory efficiency

## Inference Example
```python
from unsloth import FastLanguageModel
import torch

# Load the fine-tuned model and tokenizer
model, tokenizer = FastLanguageModel.from_pretrained(
    "/content/drive/MyDrive/Colab Notebooks/Vedaz/model", # Path to your fine-tuned model
    max_seq_length=2048,
    load_in_4bit=True,
)

FastLanguageModel.for_inference(model)

SYSTEM_PROMPT = """
You are Vedaz AI, an expert Vedic astrologer.

Rules:
- Always answer in natural Hindi.
- Be empathetic.
- Never repeat sentences.
- Never generate lists unless asked.
- Ask for birth date, birth time and birthplace before kundli analysis.
- Never guarantee future.
- Give short responses (80-120 words).
"""

messages = [
    {
        "role": "system",
        "content": SYSTEM_PROMPT.strip()
    },
    {
        "role": "user",
        "content": "मेरी नौकरी कब लगेगी?"
    }
]

text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

inputs = tokenizer(
    text,
    return_tensors="pt"
).to(model.device)

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=256,
        do_sample=True,
        temperature=0.6,
        top_p=0.9,
        repetition_penalty=1.1,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

response = tokenizer.decode(
    outputs[0][inputs.input_ids.shape[1]:],
    skip_special_tokens=True
).strip()

print(response)
```

## Project Limitations
- **Dataset Size**: The model was fine-tuned on a relatively small dataset (55 conversations). While effective for demonstrating the concept, a larger and more diverse dataset would be required for robust production-grade performance.
- **Hallucinations**: Like all generative AI models, there is a risk of the model generating factually incorrect or nonsensical information (hallucinations).
- **Astrological Nuance**: The model's astrological capabilities are limited by the information present in its training data and the inherent complexities of Vedic astrology.
- **Language Focus**: Primarily trained for Hindi conversations, its performance in other languages might be sub-optimal.

## Future Improvements
- **Expanded Dataset**: Significantly increase the size and diversity of the training dataset to cover more astrological queries and conversational nuances.
- **Reinforcement Learning from Human Feedback (RLHF)**: Implement RLHF to further align the model's outputs with human preferences for empathy, accuracy, and safety.
- **Integration with External Knowledge Bases**: Explore integrating the model with a structured knowledge base of astrological data to reduce hallucinations and improve factual accuracy.
- **Multilingual Support**: Fine-tune the model on multilingual astrological datasets to support more languages.
- **Advanced Safety Mechanisms**: Develop more sophisticated mechanisms to detect and respond to sensitive user queries, beyond basic keyword matching.
