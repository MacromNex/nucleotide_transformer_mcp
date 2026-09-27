# MCP Integration Test Prompts

## Test Date: 2025-12-24

This file contains test prompts for manual testing of the nucleotide-transformer MCP server with Claude Code.

## Tool Discovery Tests

### Prompt 1: List All Tools
"What MCP tools are available from nucleotide-transformer? Give me a brief description of each."

### Prompt 2: Tool Details
"Explain how to use the extract_dna_embeddings tool, including all parameters."

## Sync Tool Tests

### Prompt 3: Basic DNA Embedding Extraction
"Use the extract_dna_embeddings tool with sequences=['ATGAAACGCTACGGTCGCTACGGCAAACGCTAG'] and save the output."

### Prompt 4: DNA Embedding from File
"Run extract_dna_embeddings on the file examples/data/sample_sequences.txt"

### Prompt 5: Attention Visualization
"Use visualize_attention_patterns to create an attention heatmap for the sequence 'ATGAAACGCTACGGTCGCTACGGCAAACGCTAG'"

### Prompt 6: Nucleotide Prediction
"Use predict_nucleotide_probabilities to predict nucleotides for the sequence 'ATGAAACGCTACGGTCGCTACGGCAAACGCTAG'"

### Prompt 7: Error Handling Test
"Try running extract_dna_embeddings with a non-existent file '/fake/path/sequences.txt'"

## Submit API Tests (Long-Running Tasks)

### Prompt 8: Submit DNA Embedding Job
"Submit a DNA embedding extraction job using submit_dna_embeddings for the sequences in examples/data/sample_sequences.txt"

### Prompt 9: Check Job Status
"Check the status of the most recent job (use the job_id from the previous test)"

### Prompt 10: Get Job Results
"Get the results of the completed embedding job"

### Prompt 11: View Job Logs
"Show me the last 20 lines of logs for the embedding job"

### Prompt 12: List All Jobs
"List all submitted jobs and their current status using list_jobs"

### Prompt 13: Submit Attention Visualization Job
"Submit an attention visualization job using submit_attention_visualization for multiple sequences"

### Prompt 14: Submit Nucleotide Prediction Job
"Submit a nucleotide prediction job using submit_nucleotide_prediction for the sample sequences"

## Batch Processing Tests

### Prompt 15: Batch DNA Analysis
"Process multiple analysis types in batch using submit_batch_dna_analysis with analysis_type='embeddings'"

### Prompt 16: Check Batch Results
"Get the results from the batch DNA analysis job"

## Job Management Tests

### Prompt 17: Cancel a Running Job (if any)
"Cancel the currently running job (if there is one)"

### Prompt 18: Filter Jobs by Status
"List only completed jobs using list_jobs with status filter"

## End-to-End Workflow Tests

### Prompt 19: Full DNA Analysis Pipeline
"Analyze the DNA sequences in examples/data/sample_sequences.txt:
1. First extract embeddings using the sync tool
2. Then create attention visualizations
3. Finally predict nucleotide probabilities
4. Summarize all results"

### Prompt 20: Conditional Processing
"If the file examples/data/sample_sequences.txt has more than 3 sequences, submit it for batch processing. Otherwise, analyze it directly with sync tools."

### Prompt 21: Error Recovery Test
"Submit a DNA embedding job with invalid parameters. If it fails, show me the error log and suggest what might be wrong."

## Performance and Stress Tests

### Prompt 22: Large Sequence Test
"Test extract_dna_embeddings with a very long sequence (400+ nucleotides) to see if it handles it correctly"

### Prompt 23: Multiple Simultaneous Jobs
"Submit 3 different jobs simultaneously:
1. DNA embeddings
2. Attention visualization
3. Nucleotide prediction
Then check the status of all jobs"

### Prompt 24: Parameter Validation
"Test extract_dna_embeddings with various invalid parameters:
- Invalid model name
- Negative layer number
- Invalid max_positions
Show how the tool handles each error case"

## Expected Behaviors to Validate

1. **Sync tools should**:
   - Complete within 60 seconds for small inputs
   - Return structured JSON results
   - Handle errors gracefully with helpful messages
   - Support both direct sequences and file inputs

2. **Submit API should**:
   - Return job_id immediately
   - Allow status checking via get_job_status
   - Provide logs via get_job_log
   - Support job cancellation via cancel_job
   - Store results accessible via get_job_result

3. **Batch processing should**:
   - Handle multiple inputs in a single job
   - Provide consolidated results
   - Show progress for each input file

4. **Error handling should**:
   - Return clear error messages
   - Not crash the server
   - Provide actionable feedback for fixing issues

5. **Job management should**:
   - Track all submitted jobs
   - Persist job state across server restarts
   - Clean up temporary files appropriately