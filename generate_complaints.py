"""
Generate synthetic CFPB-style consumer complaints with known labels.

Output: data/synthetic_complaints.csv (columns: id, product, issue, narrative)
The product/issue columns are the ground-truth labels for the Lab 2 evaluation.
"""

import csv
import os
import random

import anthropic

# ---------- Settings ----------
MODEL = "claude-haiku-5-5"
COMPLAINTS_PER_PRODUCT = 8
OUTPUT_FILE = "data/synthetic_complaints_v2.csv"
RANDOM_SEED = 7  # same seed = same product/issue/persona plan every run

INPUT_PRICE_PER_MTOK = 0.10   # Haiku 5.5, prompt <= 100K tokens
OUTPUT_PRICE_PER_MTOK = 0.50
TOKENS_PER_MTOK = 1_000_000

# Real CFPB product and issue values (subset), so labels match the CFPB taxonomy
TAXONOMY = {
	"Credit card": [
		"Problem with a purchase shown on your statement",
		"Fees or interest",
		"Trouble using your card",
	],
	"Checking or savings account": [
		"Managing an account",
		"Problem with a lender or other company charging your account",
		"Closing an account",
	],
	"Debt collection": [
		"Attempts to collect debt not owed",
		"Written notification about debt",
		"Took or threatened to take negative or legal action",
	],
	"Mortgage": [
		"Trouble during payment process",
		"Struggling to pay mortgage",
		"Applying for a mortgage or refinancing an existing mortgage",
	],
	"Money transfer, virtual currency, or money service": [
		"Fraud or scam",
		"Money was not available when promised",
		"Other transaction problem",
	],
}

# Variety hints so the 40 complaints don't all sound the same
PERSONAS = [
	"an elderly retiree who is confused and worried",
	"a busy small-business owner who is angry and blunt",
	"a calm, detail-oriented customer who lists facts in order",
	"a young first-time customer who writes informally",
	"a customer who has already called the company several times",
	"a non-native English speaker with simple sentences",
	"a customer who threatens to switch banks",
	"a customer who is polite but firm and asks for a refund",
]

SYSTEM_PROMPT = (
	"You write realistic US consumer complaint narratives like those in the CFPB "
	"Consumer Complaint Database. Write in the first person, 80-150 words. "
	"Mask all names, dates, account numbers and amounts as XXXX, as CFPB does "
	"(for example 'XX/XX/2026' or '$XXXX'). "
	"Do not mention the product or issue category names literally; describe what happened. "
	"Output only the narrative text, with no title or preamble."
)


def build_plan():
	"""Create the list of (product, issue, persona) combinations to generate."""
	random.seed(RANDOM_SEED)
	plan = []
	for product, issues in TAXONOMY.items():
		for i in range(COMPLAINTS_PER_PRODUCT):
			issue = issues[i % len(issues)]  # spread evenly across the product's issues
			persona = random.choice(PERSONAS)
			plan.append((product, issue, persona))
	return plan


def generate_narrative(client, product, issue, persona):
	"""Ask Claude for one complaint. Returns (text, input_tokens, output_tokens)."""
	user_prompt = (
		f"Product: {product}\n"
		f"Issue: {issue}\n"
		f"Writer: {persona}\n"
		"Write the complaint."
	)
	response = client.messages.create(
		model=MODEL,
		max_tokens=1024,
		system=SYSTEM_PROMPT,
		output_config={"effort": "low"},
		messages=[{"role": "user", "content": user_prompt}],
	)
	text = "".join(b.text for b in response.content if b.type == "text").strip()
	return text, response.usage.input_tokens, response.usage.output_tokens


def main():
	client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
	os.makedirs("data", exist_ok=True)

	plan = build_plan()
	rows = []
	total_cost = 0.0

	for n, (product, issue, persona) in enumerate(plan, start=1):
		try:
			text, tok_in, tok_out = generate_narrative(client, product, issue, persona)
		except anthropic.APIError as e:
			print(f"[{n}/{len(plan)}] API error, skipped: {e}")
			continue

		cost = (tok_in * INPUT_PRICE_PER_MTOK + tok_out * OUTPUT_PRICE_PER_MTOK) / TOKENS_PER_MTOK
		total_cost += cost
		rows.append({"id": n, "product": product, "issue": issue, "narrative": text})
		print(f"[{n}/{len(plan)}] {product} | {issue}  (${cost:.5f})")

	with open(OUTPUT_FILE, "w", encoding="utf-8", newline="") as f:
		writer = csv.DictWriter(f, fieldnames=["id", "product", "issue", "narrative"])
		writer.writeheader()
		writer.writerows(rows)

	print("---")
	print(f"Saved {len(rows)} complaints to {OUTPUT_FILE}")
	print(f"Total cost: ${total_cost:.4f}")


if __name__ == "__main__":
	main()
