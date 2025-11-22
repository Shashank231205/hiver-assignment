from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

phi2_name = "microsoft/phi-2"
phi2_tokenizer = AutoTokenizer.from_pretrained(phi2_name)
phi2_model = AutoModelForCausalLM.from_pretrained(
    phi2_name,
    torch_dtype=torch.float32
)

def phi2_infer(prompt):
    """
    Runs a prompt through Phi-2 locally.
    """
    inputs = phi2_tokenizer(prompt, return_tensors="pt")
    outputs = phi2_model.generate(
        **inputs,
        max_new_tokens=150,
        pad_token_id=phi2_tokenizer.eos_token_id
    )
    return phi2_tokenizer.decode(outputs[0], skip_special_tokens=True)


distil_name = "distilgpt2"
distil_tokenizer = AutoTokenizer.from_pretrained(distil_name)
distil_model = AutoModelForCausalLM.from_pretrained(distil_name)

def distil_infer(prompt):
    """
    Runs a prompt through DistilGPT2 for sentiment classification.
    """
    inputs = distil_tokenizer(prompt, return_tensors="pt")
    outputs = distil_model.generate(
        **inputs,
        max_new_tokens=80,
        pad_token_id=distil_tokenizer.eos_token_id
    )
    return distil_tokenizer.decode(outputs[0], skip_special_tokens=True)
