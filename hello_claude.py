import anthropic

client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY automatically
print("Ask your question to Claude (type 'exit' to quit):")

input_text = input("> ")

if input_text.lower() == "exit":
    exit()


response = client.messages.create(
	model="claude-haiku-5-5",  # cheapest model, good for practice
	max_tokens=300,
	messages=[
		{
			"role": "user",
			"content": input_text,
		}
	],
)

input_tokens = response.usage.input_tokens
output_tokens = response.usage.output_tokens
if input_tokens < 100000:
    input_tokens_cost = input_tokens * 0.1/1000000
else:
    input_tokens_cost = input_tokens * 0.5/1000000

if output_tokens < 100000:
    output_tokens_cost = output_tokens * 0.5/1000000
else:
    output_tokens_cost = output_tokens * 2.5/1000000

approximate_cost = input_tokens_cost + output_tokens_cost

print(response.content[0].text)
print("---")
print(f"Tokens in: {response.usage.input_tokens}, out: {response.usage.output_tokens}")
print(f"Approximate cost: ${approximate_cost:.6f}")