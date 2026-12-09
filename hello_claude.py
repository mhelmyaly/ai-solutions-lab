import anthropic

INPUT_PRICE_PER_MTOK = 0.10      # prompt ≤ 100K
INPUT_PRICE_LONG_PER_MTOK = 0.50 # prompt > 100K

OUTPUT_PRICE_PER_MTOK = 0.50      # prompt ≤ 100K
OUTPUT_PRICE_LONG_PER_MTOK = 2.50 # prompt > 100K

messages = []
running_total_cost = 0.0

client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY automatically
print("Ask your question to Claude (type 'exit' to quit):\n")

while True:
    input_text = input("> ").strip()

    if input_text.lower() == "exit":
        break

    if not input_text: continue

    # 1. add the user's message
    messages.append({"role": "user", "content": input_text})

    try:

        response = client.messages.create(
            model="claude-haiku-5-5",  # cheapest model, good for practice
            max_tokens=1024,
            system="Keep replies under 150 words. Be concise and clear. If you are not sure, say so instead of guessing.",
            messages=messages,
            output_config={"effort": "low"},
        )
    except anthropic.APIError as e:
            print(f"API error: {e}")
            continue        

    reply = "".join(block.text for block in response.content if block.type == "text")
    print(reply)
    messages.append({"role": "assistant", "content": response.content})

    input_tokens = response.usage.input_tokens
    output_tokens = response.usage.output_tokens

    is_long_prompt = input_tokens > 100_000


    if is_long_prompt:
        input_tokens_cost = input_tokens * INPUT_PRICE_LONG_PER_MTOK/1_000_000
        output_tokens_cost = output_tokens * OUTPUT_PRICE_LONG_PER_MTOK/1_000_000
    else:
        input_tokens_cost = input_tokens * INPUT_PRICE_PER_MTOK/1_000_000
        output_tokens_cost = output_tokens * OUTPUT_PRICE_PER_MTOK/1_000_000


    approximate_cost = input_tokens_cost + output_tokens_cost
    running_total_cost += approximate_cost

    if response.stop_reason == "max_tokens":
        print()
        print("Warning: The response was cut off because it reached the maximum token limit. You may want to increase max_tokens for a longer response.")

    print("----------------------------")
    print(f" >> Tokens in: {input_tokens}, out: {output_tokens}")
    print(f" >> Approximate cost: ${approximate_cost:.6f}")
    print(f" >> Running total cost: ${running_total_cost:.6f}")
    print("----------------------------")
    print("Ask your next question to Claude (type 'exit' to quit):\n")

print("\n\nGoodbye!")