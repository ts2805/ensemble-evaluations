import json
import boto3
import pandas as pd

from phoenix.evals import QAEvaluator, HallucinationEvaluator, run_evals, RelevanceEvaluator
from phoenix.evals.models.bedrock import BedrockModel
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


class EvalPipeline:
    def __init__(self, config_path: str = "inputs/config.json", region: str = "eu-west-2"):
        self.session = boto3.Session()
        self.config = self.load_config(config_path)
        self.region = region
        self.judge = self._init_judge()
        self.qa_evaluator = QAEvaluator(self.judge)
        self.relevance_evaluator = RelevanceEvaluator(self.judge)
        self.hallucination_evaluator = HallucinationEvaluator(self.judge)
        self.lambda_client =  self.session.client("lambda", region_name=region)

    @staticmethod
    def load_config(path: str) -> dict:
        """Load configuration from a JSON file."""
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except FileNotFoundError:
            raise FileNotFoundError(f"Configuration file '{path}' not found.")
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON in config file: {e}")

    def _init_judge(self) -> BedrockModel:
        """Initialize the Bedrock judge model from config."""
        model_id = self.config.get("judge_bedrock_model_id")
        if not model_id:
            raise ValueError("Missing 'judge_bedrock_model_id' in config.")

        client = boto3.client("bedrock-runtime", region_name=self.region)
        return BedrockModel(
            client=client,
            model_id=model_id,
            temperature=0.0,
            max_tokens=512,
        )

    def get_qa_evaluator(self) -> QAEvaluator:
        return self.qa_evaluator

    def get_hallucination_evaluator(self) -> HallucinationEvaluator:
        return self.hallucination_evaluator

    def call_query_lambda(self, _record: dict) -> dict:
        """Invoke Lambda with a CPD record payload."""

        event = {
            "body": json.dumps({
                "record": _record
            }),
            "headers": {
                "Content-Type": "application/json"
            },
            "httpMethod": "POST",
            "isBase64Encoded": False
        }

        try:
            response = self.lambda_client.invoke(
                FunctionName=self.config.get("lambda_function"),
                InvocationType="RequestResponse",
                Payload=json.dumps(event),
            )

            response_payload = response["Payload"].read()
            result_wrapper = json.loads(response_payload)

            if "body" in result_wrapper:
                result = json.loads(result_wrapper["body"])
            else:
                result = result_wrapper

            return {
                "success": True,
                "result": result,
                "error": None
            }

        except Exception as e:
            return {
                "success": False,
                "result": None,
                "error": str(e)
            }

def save_results_as_html_table(df: pd.DataFrame, html_path: str = "outputs/evaluation_results.html"):
    df_html = df[[
        "input", "reference", "output",
        "qa_label", "qa_explanation",
        "hallucination_label", "hallucination_explanation"
    ]].rename(columns={
        "input": "CPD Input",
        "reference": "Expected Output",
        "output": "Actual Output",
        "qa_label": "QA Result",
        "qa_explanation": "QA Reasoning",
        "hallucination_label": "Hallucination Result",
        "hallucination_explanation": "Hallucination Reasoning"
    })

    # Pretty-print JSON if needed
    for col in ["CPD Input", "Expected Output", "Actual Output"]:
        df_html[col] = df_html[col].apply(
            lambda x: f"<pre>{json.dumps(x, indent=2)}</pre>" if isinstance(x, dict) else f"<pre>{x}</pre>"
        )

    html = f"""
    <html>
    <head>
        <meta charset="UTF-8">
        <style>
            table {{
                width: 100%;
                border-collapse: collapse;
                font-family: monospace;
                font-size: 13px;
            }}
            th, td {{
                border: 1px solid #ccc;
                padding: 8px;
                vertical-align: top;
                text-align: left;
            }}
            pre {{
                white-space: pre-wrap;
                word-wrap: break-word;
                margin: 0;
            }}
            th {{
                background-color: #f2f2f2;
            }}
        </style>
    </head>
    <body>
        <h2>Evaluation Results</h2>
        {df_html.to_html(index=False, escape=False)}
    </body>
    </html>
    """

    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"\n🌐 Saved clean HTML table to: {html_path}")



if __name__ == "__main__":
    pipeline = EvalPipeline("inputs/config.json", region="eu-west-2")
    
    # 1. Define test cases
    test_cases = [
        {
            "input": {
                "CPD Activity": "625bc6d1-63bb-ee11-a81c-6045bd0c5473",
                "Modified On": "2024-01-25 09:26:30",
                "Date": "2024-01-15",
                "Activity Type": "Other",
                "Topic": "Business/Practice",
                "Mandatory?": "No",
                "What I Learned":
                    "KTP Residential Course in management. Course recognised by the chartered management institute. 4 days of learning. Undertook Belbin form to recognise strengths, was given advice on team management and how to lead a team. I will go on the second part of the course in March"
            },
            "expected":{
                "outcome": "Needs Action", 
                "justification": "The reflection primarily describes the activity itself rather than articulating specific lessons learned. While it mentions Belbin forms and team management advice, it doesn't explain what specific insights were gained, how these learnings have influenced the registrant's competency, or how they might apply this knowledge in their architectural practice. The mention of a future course is positive but doesn't substitute for reflecting on the application of current learning. To meet requirements, the reflection should include specific lessons learned and how they will be applied to architectural practice."
                }
        },
    ]

    records = []
    for case in test_cases:
        input_record = case["input"]
        expected = case["expected"]
        result = pipeline.call_query_lambda(input_record)

        if not result["success"]:
            print("Lambda error for record:", result["error"])
            continue

        actual = result["result"]["response"]
        records.append({
            "input": json.dumps(input_record),
            "reference": expected,
            "output": actual
        })

    if not records:
        raise RuntimeError("No successful Lambda outputs to evaluate.")

    df = pd.DataFrame(records)

    # 2. Instantiate evaluators
    qa_eval = QAEvaluator(pipeline.judge)
    hallucination_eval = HallucinationEvaluator(pipeline.judge)
    relevance_eval = RelevanceEvaluator(pipeline.judge)

    # 3. Run evaluations
    qa_df, hallucination_df, relevance_df = run_evals(
        dataframe=df,
        evaluators=[qa_eval, hallucination_eval, relevance_eval],
        provide_explanation=True
    )

    # 4. Merge and show results
    merged = df.copy()
    merged["qa_label"] = qa_df["label"]
    merged["qa_explanation"] = qa_df["explanation"]
    merged["hallucination_label"] = hallucination_df["label"]
    merged["hallucination_explanation"] = hallucination_df["explanation"]

    print(merged.to_string(index=False, columns=[
        "input", "reference", "output", 
        "qa_label", "qa_explanation", 
        "hallucination_label", "hallucination_explanation"
    ]))

    # 4. Display + export
    save_results_as_html_table(merged, html_path="outputs/evaluation_results.html")