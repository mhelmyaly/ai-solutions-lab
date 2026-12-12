from collections import defaultdict
import csv
from datetime import datetime
import os
import anthropic
import json

INPUT_PRICE_PER_MTOK = 0.10      # prompt ≤ 100K
INPUT_PRICE_LONG_PER_MTOK = 0.50 # prompt > 100K
OUTPUT_PRICE_PER_MTOK = 0.50      # prompt ≤ 100K
OUTPUT_PRICE_LONG_PER_MTOK = 2.50 # prompt > 100K
TOKENS_PER_MTOK = 1_000_000

INPUT_FILE = "data/synthetic_complaints_v2.csv"
#INPUT_FILE = "data/synthetic_complaints.csv"
OUTPUT_FILE = "classified_complaints.csv"
PROMPT_FILE = "prompts/classifier_system.txt"
TAXONOMY_FILE = "data/products_issues.csv"
OUTPUT_DIR = "output"
MODEL = "claude-haiku-5-5"
ALLOWED_SENTIMENTS = {"Negative", "Neutral", "Positive"}
ALLOWED_LEVELS = {"High", "Medium", "Low"}
REQUIRED_KEYS = {"product", "issue", "sentiment", "urgency", "alternative_issue", "summary"}

issues_per_product = defaultdict(list)

def load_complaints(path):      # csv.DictReader → list of dicts
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Could not find '{path}'. Make sure the file exists before reading."
        )

    with open(path, mode="r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        data = [
        row
        for row in reader
            if row.get("narrative") and row["narrative"].strip()
        ]
        return data

def load_prompt(path):      # returns the prompt string
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Could not find '{path}'. Make sure the file exists before reading."
        )

    with open(path, mode="r", encoding="utf-8") as file:
        return file.read()

def classify(client, system_prompt, narrative): # one API call; returns the parsed dict
    """Ask Claude to classify a complaint narrative. Returns (label, input_tokens, output_tokens)."""
    user_message = f"<complaint>\n{narrative}\n</complaint>"

    response = client.messages.create(
            model=MODEL,
            max_tokens=1024,
            system=system_prompt,
            output_config={"effort": "low"},
            messages=[{"role": "user", "content": user_message}],
        )


    label = "".join(b.text for b in response.content if b.type == "text").strip()
    return parse_and_verify_json(label), response.usage.input_tokens, response.usage.output_tokens

def parse_and_verify_json(raw_response):
    # 1. Clean common Markdown wrappers if the model added them
    cleaned = raw_response.strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[7:]
    elif cleaned.startswith("```"):
        cleaned = cleaned[3:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    cleaned = cleaned.strip()

    # 2. Parse the JSON string into a Python dictionary
    try:
        parsed_data = json.loads(cleaned)
    except json.JSONDecodeError as e:
        print(f"Invalid JSON format: {e}")
        return None

    # 3. Verify it is a dictionary and contains all required keys
    if not isinstance(parsed_data, dict):
        print("Error: JSON output is not an object/dictionary.")
        return None

    missing_keys = REQUIRED_KEYS - parsed_data.keys()
    if missing_keys:
        print(f"Error: Missing expected keys: {missing_keys}")
        return None

    return parsed_data

def load_taxonomy(file_path):
    issues_per_product = defaultdict(list)

    with open(file_path, mode="r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            product = row.get("Product", "").strip()
            issue = row.get("Issue", "").strip()

            # Skip empty rows and avoid duplicate issues per product
            if product and issue and issue not in issues_per_product[product]:
                issues_per_product[product].append(issue)

    # Convert to a standard dict and extract the list of unique products
    issues_per_product = dict(issues_per_product)
    print(f"Loaded taxonomy: {len(issues_per_product)} products with issues.")
    return issues_per_product

def validate(result):             # returns a list of problems (empty list = OK)
    if result is None: 
        return ["No valid JSON returned"]
    
    problems = []

    # 1. Catch any missing keys first
    missing_keys = REQUIRED_KEYS - result.keys()
    if missing_keys:
        problems.append(f"Missing required keys: {sorted(missing_keys)}")

    # 2. Validate Sentiment (Negative, Neutral, Positive)
    if "sentiment" in result:
        sentiment = result["sentiment"]
        if sentiment is None or str(sentiment).strip() not in ALLOWED_SENTIMENTS:
            problems.append(
                f"Invalid 'sentiment': '{sentiment}' (must be Negative, Neutral, or Positive)"
            )

    # 3. Validate Urgency (High, Medium, Low)
    for field in ["urgency"]:
        if field in result:
            val = result[field]
            if val is None or str(val).strip() not in ALLOWED_LEVELS:
                problems.append(
                    f"Invalid '{field}': '{val}' (must be High, Medium, or Low)"
                )

    # 4. Validate product and issue against global issues_per_product
    if "product" in result and "issue" in result:
        product = str(result["product"] or "").strip()
        issue = str(result["issue"] or "").strip()

        if product not in issues_per_product:
            problems.append(f"Invalid product: '{product}'")
        elif issue not in issues_per_product[product]:
            problems.append(f"Invalid issue '{issue}' for product '{product}'")

    # 5. Validate summary is not None or blank
    if "summary" in result:
        summary = result["summary"]
        if summary is None or not str(summary).strip():
            problems.append("Invalid 'summary': cannot be empty.")
    
    # 6. alternative_issue: null, or a different valid issue under the same product
    
    alt = result.get("alternative_issue")
    if is_empty(alt): alt = None
    if alt is not None:
        alt = str(alt).strip()
        product = str(result.get("product") or "").strip()
        if product in issues_per_product and alt not in issues_per_product[product]:
            problems.append(f"Invalid alternative_issue '{alt}' for product '{product}'")
        elif alt == str(result.get("issue") or "").strip():
            problems.append("alternative_issue must differ from issue")

    return problems

def derive_confidence(result, problems):
    """Business rule: confidence is decided by code, not by the model."""
    if result is None or problems:
        return "Low"        # invalid output: never auto-route
    if is_empty(result.get("alternative_issue")):
        return "High"       # only one issue fits
    return "Medium"         # two issues plausible

def is_empty(value):
    """True for None, '', 'null', 'none' in any letter case."""
    return value is None or str(value).strip().lower() in ("", "null", "none")

def evaluate(rows):             # compares predictions with the true labels
    total_valid = 0
    invalid_count = 0
    medium_confidence_count = 0

    correct_product = 0
    correct_issue = 0

    per_product_stats = defaultdict(lambda: {"total": 0, "product_correct": 0, "issue_correct": 0})
    misclassified_ids = []

    for row in rows:
        row_id = row.get("id", "unknown")
        true_product = str(row.get("product", "")).strip()
        true_issue = str(row.get("issue", "")).strip()
        pred = row.get("predicted_label")
        problems = row.get("problems", "")

        # 1. Check if prediction is missing, not a dict, or fails validation
        if not isinstance(pred, dict) or len(problems) > 0:
            invalid_count += 1
            misclassified_ids.append(row_id)
            continue

        total_valid += 1
        pred_product = str(pred.get("product", "")).strip()
        pred_issue = str(pred.get("issue", "")).strip()
        confidence = str(pred.get("confidence", "")).strip()

        # 2. Count medium confidence predictions
        if confidence == "Medium":
            medium_confidence_count += 1

        # 3. Compare predictions against ground truth
        prod_match = (pred_product == true_product)
        issue_match = (pred_issue == true_issue)

        if prod_match:
            correct_product += 1
        if issue_match:
            correct_issue += 1

        if not (prod_match and issue_match):
            misclassified_ids.append(row_id)

        # 4. Update per-product stats
        per_product_stats[true_product]["total"] += 1
        if prod_match:
            per_product_stats[true_product]["product_correct"] += 1
        if issue_match:
            per_product_stats[true_product]["issue_correct"] += 1

    # Calculate overall percentages safely
    product_accuracy = (correct_product / total_valid * 100) if total_valid else 0.0
    issue_accuracy = (correct_issue / total_valid * 100) if total_valid else 0.0

    # Print the formatted evaluation report
    print("=" * 55)
    print("              CLASSIFICATION EVALUATION REPORT")
    print("=" * 55)
    print(f"Total Records:         {len(rows)}")
    print(f"Valid Predictions:     {total_valid}")
    print(f"Invalid Outputs:       {invalid_count}")
    print(f"Medium Confidence (review):  {medium_confidence_count}")
    print("-" * 55)
    print(f"Overall Product Acc.:  {product_accuracy:.2f}% ({correct_product}/{total_valid})")
    print(f"Overall Issue Acc.:    {issue_accuracy:.2f}% ({correct_issue}/{total_valid})")
    print("-" * 55)
    print("Accuracy Per Product:")

    if not per_product_stats:
        print("  No valid predictions to display.")
    else:
        for prod, stats in per_product_stats.items():
            t = stats["total"]
            p_acc = (stats["product_correct"] / t * 100) if t else 0.0
            i_acc = (stats["issue_correct"] / t * 100) if t else 0.0
            print(f"  * {prod} (n={t}):")
            print(f"      Product Acc: {p_acc:.2f}% | Issue Acc: {i_acc:.2f}%")

    print("-" * 55)
    if misclassified_ids:
        print(f"Misclassified IDs ({len(misclassified_ids)}): {', '.join(map(str, misclassified_ids))}")
    else:
        print("Misclassified IDs (0): None")
    print("=" * 55)

def save_results(rows, output_path): # output/classified.csv
    # Ensure the output directory exists (e.g., "data/")
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    fieldnames = [
        "id",
        "narrative",
        "true_product",
        "true_issue",
        "pred_product",
        "pred_issue",
        "alternative_issue",
        "product_correct",
        "issue_correct",
        "sentiment",
        "urgency",
        "confidence",
        "summary",
        "validation_problems",
        "cost",
    ]

    with open(output_path, mode="w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for row in rows:
            true_product = str(row.get("product", "")).strip()
            true_issue = str(row.get("issue", "")).strip()
            pred = row.get("predicted_label")

            # Check if prediction is a valid dictionary and collect validation problems
            if isinstance(pred, dict):
                problems = row.get("problems", "").split("; ") if row.get("problems") else []
                pred_product = str(pred.get("product", "")).strip()
                pred_issue = str(pred.get("issue", "")).strip()
                alternative_issue = str(pred.get("alternative_issue") or "")
                sentiment = str(pred.get("sentiment", "")).strip()
                urgency = str(pred.get("urgency", "")).strip()
                confidence = str(pred.get("confidence", "")).strip()
                summary = str(pred.get("summary", "")).strip()
            else:
                problems = ["Invalid or missing JSON prediction"]
                pred_product = ""
                pred_issue = ""
                alternative_issue = ""
                sentiment = ""
                urgency = ""
                confidence = ""
                summary = ""

            # Evaluate correctness only if there are no validation problems
            is_valid = len(problems) == 0
            product_correct = (pred_product == true_product) if is_valid else False
            issue_correct = (pred_issue == true_issue) if is_valid else False

            writer.writerow({
                "id": row.get("id", ""),
                "narrative": row.get("narrative", ""),
                "true_product": true_product,
                "true_issue": true_issue,
                "pred_product": pred_product,
                "pred_issue": pred_issue,
                "alternative_issue": alternative_issue,
                "product_correct": product_correct,
                "issue_correct": issue_correct,
                "sentiment": sentiment,
                "urgency": urgency,
                "confidence": confidence,
                "summary": summary,
                "validation_problems": " | ".join(problems) if problems else "None",
                "cost": row.get("cost", 0.0),
            })

    print(f"Saved {len(rows)} classified records to {output_path}")

def main():
    global issues_per_product
    rows =  load_complaints(INPUT_FILE)
    # rows = rows[:3]
    issues_per_product = load_taxonomy(TAXONOMY_FILE)
    prompt = load_prompt(PROMPT_FILE)
    prompt = prompt + f"\n<taxonomy>\n{json.dumps(issues_per_product, indent=2)}\n</taxonomy>"
    
    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY

    for row in rows:
        narrative = row["narrative"]
        result, tok_in, tok_out = classify(client, prompt, narrative)
        problems = validate(result)
        if isinstance(result, dict):
            result["confidence"] = derive_confidence(result, problems)
       
        is_long_prompt = tok_in > 100_000
        
        if is_long_prompt:
            input_tokens_cost = tok_in * INPUT_PRICE_LONG_PER_MTOK/TOKENS_PER_MTOK
            output_tokens_cost = tok_out * OUTPUT_PRICE_LONG_PER_MTOK/TOKENS_PER_MTOK
        else:
            input_tokens_cost = tok_in * INPUT_PRICE_PER_MTOK/TOKENS_PER_MTOK
            output_tokens_cost = tok_out * OUTPUT_PRICE_PER_MTOK/TOKENS_PER_MTOK
    
        cost = input_tokens_cost + output_tokens_cost
        
        row["problems"] = "; ".join(problems)   # empty string means valid
        row["valid"] = len(problems) == 0
        row["predicted_label"] = result
        row["input_tokens"] = tok_in
        row["output_tokens"] = tok_out
        row["cost"] = cost
        
        print(f"[{row['id']}] done")
   
    evaluate(rows)                        # called once, after the loop: only counting
    save_results(rows, OUTPUT_DIR + "/" + datetime.now().strftime("%d%m%y-%H-%M-%S") + "_" + OUTPUT_FILE)  # save all rows, including invalid ones

    
if __name__ == "__main__":
    main()
