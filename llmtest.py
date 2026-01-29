from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# Load model
print("Loading AI model...")
model_name = "distilgpt2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

text = "The moon was shining bright at night, and there was a little girl strolling down the dark street when "
print(f"\nStarting text: '{text}'")
print("\nGenerating word by word...\n")

current_text = text
newline_count = 0

# Tokens we explicitly forbid
BAD_TOKENS = {
    tokenizer.encode("�")[0],     # block Unicode replacement char
    tokenizer.eos_token_id        # handle stop token manually
}

temperature = 0.8

for step in range(30):
    print(f"--- Step {step + 1} ---")
    print(f"Current: '{current_text}'")

    input_ids = tokenizer.encode(current_text, return_tensors="pt")

    with torch.no_grad():
        logits = model(input_ids).logits[0, -1, :]

    # Temperature scaling
    logits = logits / temperature

    # Hard-ban bad tokens
    for bad_id in BAD_TOKENS:
        logits[bad_id] = -float("inf")

    # Convert to probabilities
    probs = torch.softmax(logits, dim=0)

    # ---- DISPLAY TOP 5 (for inspection only) ----
    display_probs, display_indices = torch.topk(probs, 5)

    print("Top 5 next token predictions:")
    for i, (p, idx) in enumerate(zip(display_probs, display_indices)):
        token = tokenizer.decode([idx])
        print(f"  {i+1}. '{token}' ({p.item() * 100:.1f}%)")

    # ---- GREEDY DECODING (ACTUAL GENERATION) ----
    next_token_id = torch.argmax(probs).item()
    next_word = tokenizer.decode([next_token_id])

    # Newline control
    if next_word == "\n":
        newline_count += 1
        if newline_count >= 2:
            print("⏹ Too many newlines. Stopping.")
            break
    else:
        newline_count = 0

    current_text += next_word

    print(f"✓ Chosen: '{next_word}'")
    print(f"New text: '{current_text}'\n")

print(f"\nFinal generated text: '{current_text}'")
