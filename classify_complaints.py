import anthropic

client = anthropic.Anthropic()  # Reads ANTHROPIC_API_KEY automatically

response = client.messages.create(
	model="claude-haiku-5-5",
	max_tokens=300,
	messages=[
		{
			"role": "user",
			"content": "In 3 bullet points, how can AI help a retail bank's complaints team?",
		}
	],
)

print(response.content[0].text)
print("---")
print(f"Tokens in: {response.usage.input_tokens}, out: {response.usage.output_tokens}")
