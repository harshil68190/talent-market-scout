# Generate the two required live sample runs

These folders are intentionally not pre-populated with fabricated market results. After adding valid LLM and Adzuna credentials to `.env`, run these commands from the project root:

```bash
python run_cli.py "Data Analyst, Bangalore" --out samples/clear_request
python run_cli.py "Engineer, Texas" --out samples/ambiguous_request
```

Each run writes `brief.json`, `brief.md`, and `questions.json`. Check that the second run actually paused for clarification and that the answers are present in `questions.json` before submitting. Keep the generated outputs in the repository so reviewers can inspect the exact results.
