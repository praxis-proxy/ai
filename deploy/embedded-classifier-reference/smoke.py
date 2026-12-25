"""Send reference traffic; verify real classifier evidence separately from HTTP 200."""
import argparse
import json
import uuid
from pathlib import Path
from urllib.request import Request, urlopen

parser = argparse.ArgumentParser(description=__doc__)
sub = parser.add_subparsers(dest="command", required=True)
send = sub.add_parser("send")
send.add_argument("--ordinary", default="http://localhost:8080")
send.add_argument("--eligible", default="http://localhost:8081")
send.add_argument("--output", type=Path, required=True)
verify = sub.add_parser("verify")
verify.add_argument("--requests", type=Path, required=True)
verify.add_argument("--receipts", type=Path, required=True)
verify.add_argument("--off", action="store_true")

def run(args):
    if args.command == "send":
        cases = [(args.ordinary, None, "What is the capital of France?"),
                 (args.eligible, "SIMPLE", "What is the capital of France?"),
                 (args.eligible, "REASONING", "Prove by mathematical induction that the sum of the first n odd positive integers equals n squared.")]
        results = []
        for base, label, text in cases:
            request_id = "reference-" + uuid.uuid4().hex
            body = json.dumps({"model": "reference", "messages": [{"role": "user", "content": text}]}).encode()
            request = Request(base.rstrip("/") + "/v1/chat/completions", data=body,
                              headers={"Content-Type": "application/json", "X-Request-ID": request_id})
            with urlopen(request, timeout=10) as response:
                if response.status != 200:
                    raise SystemExit("HTTP request failed")
                if json.loads(response.read()) != {"synthetic": True}:
                    raise SystemExit("Response did not come from the reference upstream")
            results.append({"request_id": request_id, "expected_label": label})
        args.output.write_text(json.dumps(results, indent=2))
        print("HTTP requests completed. Verify eligible evidence in gateway access receipts next.")
        return
    records = [json.loads(line) for line in args.receipts.read_text().splitlines() if line.strip()]
    for case in json.loads(args.requests.read_text()):
        if case["expected_label"] is None:
            continue
        matches = [r for r in records if r.get("request_header.x-request-id") == case["request_id"]]
        if len(matches) != 1:
            raise SystemExit("Expected exactly one correlated eligible receipt")
        row = matches[0]
        if args.off:
            valid = all(row.get("metadata.semantic_classifier." + key) in (None, "", "-")
                        for key in ("outcome", "usable", "label"))
        else:
            valid = (row.get("metadata.semantic_classifier.outcome") == "classified"
                     and row.get("metadata.semantic_classifier.usable") == "true"
                     and row.get("metadata.semantic_classifier.label") == case["expected_label"])
        if not valid:
            raise SystemExit("Classification evidence check failed (HTTP 200 alone is insufficient)")
    print("Receipt checks passed")

if __name__ == "__main__":
    run(parser.parse_args())
