# light-llm

English multi-turn chat with a small local model trained from scratch. The project learns a tokenizer from its English corpus, initializes a Llama-compatible decoder randomly, pretrains it on text, and applies supervised chat training to our own checkpoint. The Python CLI streams text and keeps conversation history in memory while the process runs.

## Train a proof of concept

Use a Python version supported by the [PyTorch build](https://pytorch.org/get-started/locally/) for your machine. Run the commands from the repo root. The chat CLI itself uses only the standard library and supports Python 3.10 or newer.

```text
python -m pip install -r requirements-training.txt
python -m training pretrain --data training/demo/pretrain.jsonl --validation training/demo/pretrain-validation.jsonl --output .local/light-base --steps 40
python -m training sft --data training/demo/sft.jsonl --validation training/demo/sft-validation.jsonl --checkpoint .local/light-base --output .local/light-chat --steps 300 --learning-rate 0.001
```

The demo data consists of original examples for validating the pipeline. The model uses a 256-token context and two 32-dimensional attention heads, a width supported by the vLLM CPU backend. Its held-out losses are diagnostics for the run. Store real pretraining data as JSONL with one `{"text": "..."}` document per line. Store chat data as JSONL with one `{"messages": [{...}]}` conversation per line. Chat roles alternate between user and assistant, with an optional initial system message. Only assistant spans and their end tokens contribute to the supervised loss. Training stages save their model, tokenizer, chat template, and metrics to new directories.

The additional `training/demo/sft-expanded.jsonl` contains 100 original English conversations covering greetings, assistant capabilities, simple questions and writing. To train using both sets in PowerShell, combine the JSONL files and train a new candidate:

```powershell
python -c "from pathlib import Path; a=Path('training/demo/sft.jsonl').read_text(encoding='utf-8'); b=Path('training/demo/sft-expanded.jsonl').read_text(encoding='utf-8'); Path('.local/sft-combined.jsonl').write_text(a.rstrip() + '\n' + b, encoding='utf-8')"
python -m training sft --data .local/sft-combined.jsonl --validation training/demo/sft-validation.jsonl --checkpoint .local/light-base --output .local/light-chat-expanded --steps 4000 --learning-rate 0.0005
```

The expanded demo includes the prompt `Hi, good morning` from a reported failure. Treat that prompt as a training example when evaluating this candidate. Compare held-out prompts and validation loss before using a candidate in the running service.

## Export and serve

Keep the local `.local/light-chat` directory with Safetensors for vLLM. Convert the same checkpoint to GGUF for llama.cpp and Ollama using a checkout of [llama.cpp](https://github.com/ggml-org/llama.cpp) and its converter dependencies. Record the converter version alongside the resulting model.

```text
python path/to/llama.cpp/convert_hf_to_gguf.py .local/light-chat --outfile .local/light-chat-f16.gguf --outtype f16
```

Use F16 to check export parity first. When a larger checkpoint is ready, try `llama-quantize` with `Q4_K_M` and repeat the quality and speed measurements on the quantized file. Start one runtime at a time during performance measurements and bind it to loopback. Set each runtime's context to match the checkpoint.

### llama.cpp on Windows

Install `llama-server` from the [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases). Pass the saved Jinja template explicitly so the server renders the same prompt format used in training.

```powershell
llama-server -m .local/light-chat-f16.gguf --alias light-llm --jinja --chat-template-file .local/light-chat/chat_template.jinja --ctx-size 256 --parallel 1 --n-gpu-layers 0 --host 127.0.0.1 --port 8080
```

### Ollama on Windows

Start [Ollama for Windows](https://docs.ollama.com/windows) and import the same GGUF. For a comparable CPU run, use the `num_gpu` setting in the Modelfile and confirm that `ollama ps` shows CPU execution after the first request.

```powershell
ollama create light-llm -f training/Modelfile
$env:LIGHT_LLM_BASE_URL = 'http://127.0.0.1:11434/v1'
```

### vLLM on Linux or WSL2

Install [vLLM for the host's CPU or GPU](https://docs.vllm.ai/en/latest/getting_started/installation/). Run the server from a Linux shell with access to the local checkpoint directory.

```bash
vllm serve .local/light-chat --served-model-name light-llm --chat-template .local/light-chat/chat_template.jinja --max-model-len 256 --max-num-seqs 1 --host 127.0.0.1 --port 8000
export LIGHT_LLM_BASE_URL=http://127.0.0.1:8000/v1
```

### vLLM CPU with Docker Desktop

Use the official [vLLM CPU image](https://docs.vllm.ai/en/latest/getting_started/installation/cpu/) on the Linux engine. Mount the local checkpoint read-only and publish the server to Windows loopback.

```powershell
$checkpointPath = (Resolve-Path .local/light-chat).Path
docker run --rm --shm-size 1g -p 127.0.0.1:8000:8000 `
  --mount "type=bind,source=$checkpointPath,target=/model,readonly" `
  -e HF_HUB_OFFLINE=1 -e OMP_NUM_THREADS=4 -e VLLM_CPU_OMP_THREADS_BIND=nobind `
  vllm/vllm-openai-cpu:v0.34.0-x86_64 /model --served-model-name light-llm `
  --chat-template /model/chat_template.jinja --host 0.0.0.0 --max-model-len 256 `
  --max-num-seqs 1 --max-num-batched-tokens 256 --dtype float32 --enforce-eager `
  --kv-cache-memory-bytes 134217728
$env:LIGHT_LLM_BASE_URL = 'http://127.0.0.1:8000/v1'
```

### Chat

```text
python -m light_llm chat --max-tokens 32
python -m light_llm chat --max-tokens 32 --prompt "Say hello in one short sentence."
```

The defaults are `http://127.0.0.1:8080/v1` and `light-llm`. Override them with `--base-url` and `--model`, or with `LIGHT_LLM_BASE_URL` and `LIGHT_LLM_MODEL`. Set `LIGHT_LLM_API_KEY` when the endpoint requires a bearer token. Enter `/reset` to clear the conversation, including when it has grown beyond the runtime's context window. Enter `/quit` to exit.

### Open WebUI with Docker Compose

After training the demo checkpoint, run `docker compose up -d --wait` from the repo root on Docker Desktop's Linux engine. Open `http://127.0.0.1:3000`, select `light-llm`, and try `Say hello in one short sentence.` The test instance accepts local requests without a login. Open WebUI is published only on loopback, and the model API is accessible within the Compose network. Set `LIGHT_LLM_WEBUI_PORT` before starting if you need a different local port. Use `docker compose stop` to stop the services while keeping the chat data.

## Evaluate a runtime

Repeat the commands below for each runtime on the v0 candidate, with a context of at least 1024 tokens to accommodate the evaluation prompts and answers. Use a separate report and reviews file for each run. Record the runtime version, model revision or GGUF SHA-256, device, launch settings, and model load time from runtime logs when available.

```text
python -m light_llm smoke
python -m light_llm collect --output results/llama-cpp-answers.json
python -m light_llm benchmark --output results/llama-cpp-performance.json
python -m light_llm score results/llama-cpp-reviews.json
```

- `smoke` makes a streaming single-turn request and checks that the next turn recalls its context.
- `collect` records answers and per-turn rubrics for the 40 English cases in `eval/english_chat.json`. Require each answer to follow its English prompt and pass its rubric. All turns must pass for the case to pass. Create a JSON object mapping all 40 case IDs to `true` or `false`. `score` exits successfully at 32 or more passes and reports results by category.
- `benchmark` sends one warm-up request and then 20 sequential streaming requests by default. The report includes the warm-up request duration, nearest-rank p95 time to first text, and median generation rate based on reported completion tokens and the first-to-last text interval. The Windows targets are p95 at most 4 seconds and median at least 8 tokens/s. The warm-up duration includes request time and can include model loading, depending on the runtime. Record model load time separately where available. Benchmarking requires streaming usage counts.

## Build toward v0

1. Prove that training, Safetensors export, and GGUF conversion work on the Windows CPU. Check that an English prompt produces text when served by each runtime.
2. Build an English corpus from original, public-domain, or permissively licensed text. Keep provenance and license metadata per source. Deduplicate before making document-level training and validation splits. Keep the 40 chat evaluation cases out of all tokenizer, pretraining, and supervised training data.
3. Train a roughly 20M-parameter pilot on that corpus. A starting configuration is 9 layers, hidden size 384, intermediate size 1024, 6 attention heads, vocabulary 8192, and a 1024-token context. Use a small pilot run to measure tokens per second, memory, and held-out loss before budgeting a larger run. The trainer currently loads encoded examples into memory.
4. Build a separate English instruction and conversation dataset and train the chat stage on the best held-out pretraining checkpoint. Review failures by category and use independent examples when iterating on the data.
5. Release v0 after llama.cpp, Ollama, and vLLM pass the smoke and quality checks and the Windows runtimes meet the performance targets.

### Corpus and reasoning experiments

```text
python -m training.nltk_corpus --output .local/corpus-nltk.jsonl
python -m training.prepare_corpus --input .local/corpus-nltk.jsonl --output .local/corpus-nltk-v1
python -m training.reasoning_data --output .local/reasoning-v1
```

The NLTK sample uses 12 older literary works, with source URLs and the SHA-256 of the source archive recorded in each row. Verify the rights for each edition and the intended jurisdictions before distributing models trained on it. Its historical literary style is useful for a pipeline pilot and is a limited source for modern conversations.

The corpus preparation command requires `text`, `source`, `revision` and `license` in every JSONL record. It deduplicates complete documents and splits by document. It does not detect near duplicates, evaluation contamination, or verify licensing. Review these separately before training.

The reasoning generator makes disjoint number ranges and templates for train, validation and test, with 60 cases per category per split. The training file contains direct and brief-explanation variants. The 180 test cases should be held out until after selecting a candidate.

Each training command saves a resumable checkpoint every 100 steps by default. Set `--save-every` to change the interval. The default training time limit is 7200 seconds, and `--max-seconds` can set a shorter limit. Resuming requires matching input contents, batch size, learning rate, seed, device and thread count. Use a new output name to preserve earlier files:

```text
python -m training pretrain --data .local/corpus-nltk-v1/train.jsonl --validation .local/corpus-nltk-v1/validation.jsonl --output .local/resumed-run --resume .local/earlier-run-step-00000100 --steps 200 --hidden-size 384 --intermediate-size 1024 --layers 9 --heads 6 --vocab-size 8192 --context 1024 --batch-size 1
python -m training.validate --stage pretrain --data .local/corpus-nltk-v1/validation.jsonl --output results/checkpoints.json .local/earlier-run-step-00000100 .local/resumed-run
python -m light_llm.reasoning --data .local/reasoning-v1/validation.jsonl --base-url http://127.0.0.1:8000/v1 --output results/reasoning-validation.json
```

The reasoning report includes results per case and mode, token usage when the server supplies it, latency, and a seeded sample of up to 10 cases per category per mode for manual review. Outputs must use the requested answer format to pass the automatic check. Review the explanations and report pass rates before promoting a candidate.

The optional Dolly preparation step downloads a pinned third-party mirror of Databricks Dolly, removes duplicate instructions and exact evaluation-prompt overlaps, filters examples exceeding the checkpoint context, then splits train and validation by instruction. The mirror's SHA-256 is different from the current upstream file, so the manifest records both the mirror and upstream. The dataset is CC BY-SA 3.0 and its contexts may include material from other sources. Review attribution, share-alike and source obligations before releasing any derived artifact.

```text
python -m training.dolly_data --checkpoint .local/english-pilot-v1 --output .local/dolly-v1
python -m training.mix_corpus --corpus .local/corpus-nltk-v1/train.jsonl --instructions .local/dolly-v1/train.jsonl --output .local/mixed-pretrain-v1.jsonl
python -m training sft --data .local/dolly-v1/train.jsonl --validation .local/dolly-v1/validation.jsonl --checkpoint .local/english-pilot-v1 --output .local/dolly-run --steps 1000 --save-every 250 --batch-size 1 --learning-rate 0.0001
```

When using a different tokenizer, filter each existing split independently with `python -m training.filter_context --data INPUT --checkpoint CHECKPOINT --output OUTPUT`. Keep the original train/validation membership so examples used in pretraining remain outside validation.

To give short conversational examples greater weight in a pilot without changing the validation split, use `python -m training.mix_sft --instructions .local/dolly-v1/train.jsonl --conversation .local/sft-combined.jsonl --repeat 20 --output .local/sft-balanced-v1.jsonl`. Repeated rows are training samples, so their count does not represent new information. Keep the independent validation and test splits out of this mixture.
