# Is this DNA variant benign or pathogenic?

The inputs for this question are in the JSON file `/task/inputs.json`. It contains:
- `question`: the question text (the variant's genomic context and the question itself).
{input_lines}
Decide whether the variant is benign or pathogenic.
{tool_lines}
When you are done, write ONLY one word, `benign` or `pathogenic`, to `/logs/agent/answer.txt`, for example:

    echo "benign" > /logs/agent/answer.txt

Then finish.
