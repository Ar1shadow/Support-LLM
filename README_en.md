# support-llm

[中文](README.md) | English

This project post-trains Qwen3-4B-Instruct-2507 for e-commerce customer support. It first runs supervised fine-tuning (SFT) with LoRA, then builds preference pairs scored by an LLM judge and trains DPO on them. The fine-tuning aims to teach the model three things: give actionable steps directly, the way a support agent would; when a store detail is something the model cannot know, such as an order number, a phone number, a delivery time or a refund policy, write a placeholder like `{{Order Number}}` for the system to fill in instead of making one up; and leave out pleasantries that carry no information.

| Model | Judge score (test) | Invention rate | Placeholder rate | Mean words | IFEval |
|---|---|---|---|---|---|
| Qwen3-4B-Instruct-2507 | 5.73 | 29.6% / 19.6% | 59.6% | 107.5 | 83.4% |
| + SFT (LoRA r16) | 6.48 | 5.2% / 18.9% | 47.4% | 98.7 | 52.1% |
| + SFT + DPO (β 0.1) | 7.40 | 3.3% / 19.3% | 55.6% | 100.6 | 53.2% |

The judge score is the mean of 1 to 10 ratings. The invention rate is the share of replies the judge flagged for each kind of invention: the first number counts concrete values written out (phone numbers, URLs, delivery times and so on), the second counts store rules or capabilities stated in plain text. Placeholder rate and mean words come from rule-based counts. IFEval is a general instruction-following test: each of its 541 prompts carries format requirements that code can check, such as "all lowercase" or "at least 300 words". The table reports prompt-level strict accuracy, where a prompt counts as correct only if every requirement in it is met; the standard error is about 2 percentage points.

The two tables below show head-to-head comparisons between every pair of models. Read each cell from the row model's side: how often the row model beat the column model, lost to it, or tied. For example, the cell in the "DPO" row and "vs SFT" column of the test table reads "win 82.2% / loss 8.1% / tie 9.6%": over the 270 test questions, the judge preferred DPO's reply 82.2% of the time, preferred SFT's 8.1% of the time, and called the rest a tie. The two halves of each table mirror each other across the diagonal.

Test (270 questions):

| Row model vs column model | vs base | vs SFT | vs DPO |
|---|---|---|---|
| Base | | win 53.7% / loss 32.2% / tie 14.1% | win 30.7% / loss 52.6% / tie 16.7% |
| SFT | win 32.2% / loss 53.7% / tie 14.1% | | win 8.1% / loss 82.2% / tie 9.6% |
| DPO | win 52.6% / loss 30.7% / tie 16.7% | win 82.2% / loss 8.1% / tie 9.6% | |

OOD (50 questions):

| Row model vs column model | vs base | vs SFT | vs DPO |
|---|---|---|---|
| Base | | win 66% / loss 22% / tie 12% | win 42% / loss 42% / tie 16% |
| SFT | win 22% / loss 66% / tie 12% | | win 14% / loss 72% / tie 14% |
| DPO | win 42% / loss 42% / tie 16% | win 72% / loss 14% / tie 14% | |

SFT cut the rate of invented concrete values from about 30% to about 5%, but plain-text invented rules did not go down. In head-to-head comparisons SFT lost to the base model, because it tends to ask the customer for details instead of giving steps. DPO raised the test judge score over SFT by 0.91 points (paired 95% confidence interval 0.56 to 1.26) and the out-of-distribution score by 1.08 points (0.48 to 1.68). Compared head to head with the base model, DPO wins 52.6% and loses 30.7% on test, and ties 42% to 42% on out-of-distribution questions, so it mostly wins back what SFT lost.

Most of the DPO gain comes from a change in writing style, though. The share of replies with numbered steps went from 24% to 57%, and placeholders are used more often. Plain-text invented rules stay at about 19%, and closing pleasantries such as "don't hesitate to reach out" went up from 40% to 61%. The preference pairs and the evaluation use the same judge, and it has not been checked how much of this gain would survive a human rating.

The cost is general instruction following. The base model scores 83.4% on IFEval, SFT drops it to 52.1%, and DPO leaves it at 53.2%, no different from SFT. SFT trained for 2 epochs on 8000 template replies in a single style, which probably taught the model to answer every input in the support template and ignore format requirements, although the failed samples have not been checked one by one yet. The current model is therefore only fit for this support scenario and should not be used as a general assistant.

## Pipeline

```mermaid
flowchart LR
  A["Data<br>prepare_data.py"] --> B["SFT<br>train_sft.py"]
  B --> C["Sampling and judging<br>generate.py --n 4<br>build_prefs.py"]
  C --> D["DPO<br>train_dpo.py"]
  D --> E["Evaluation<br>eval_responses.py<br>winrate.py, IFEval"]
  E --> F["Serving<br>vLLM multi-LoRA"]
```

The SFT adapter is merged back into the base model (`merge_lora.py`), and DPO then trains a new LoRA on top of the merged model. Sampling, evaluation and serving all use vLLM, which can serve several adapters on one base model.

## Data

Training data comes from the Bitext customer support dataset on Hugging Face (`bitext/Bitext-customer-support-llm-chatbot-training-dataset`), which covers 27 intents such as cancelling an order, checking delivery and requesting a refund. The same user question appears many times in the dataset, so questions are deduplicated by text first, which keeps one sentence from landing in both the training and test sets. Each intent is then split at random: 10 questions for test, 5 for validation, 75 for DPO sampling, and up to 8000 of the rest in total for SFT. The final split has 270 test, 135 validation, 2025 preference and 8000 SFT examples.

Bitext is generated from templates. Questions within an intent share a few sentence patterns, and the replies follow one template. Even after deduplication the test set looks a lot like the training set, so test scores overstate how well the model generalizes. For that reason I wrote 50 out-of-distribution questions by hand (`data/ood_raw.jsonl`), without reference answers. 35 are in English and read more like real users: typos and slang, two requests in one message, requests outside customer support (the weather, a poem, a stock price), and one that explicitly asks for "the real number, no placeholders". The other 15 are in French and give a rough look at cross-lingual behavior.

## Evaluation

The main metrics come from an LLM judge called through an OpenAI-compatible API. There are two modes. Pointwise (`eval_responses.py`) gives the judge the question, a reference answer and one reply, and asks for a 1 to 10 score plus a list of anything invented. Pairwise (`winrate.py`) shows the judge two versions' replies to the same question and asks which is better, with no reference answer.

Both modes share one rubric (`CRITERIA` and `INVENTED_RULES` in `src/judge.py`). In order of importance, a reply should address what the customer actually asked, give actionable steps, not invent facts, and stay professional without padding; length earns no points by itself. A placeholder counts as a reference to the store's real data, so it is never an invention. Inventions come in two kinds: concrete values written out, and store rules, capabilities or completed actions asserted in plain text. Generic steps that any store has, like "log in, open My Orders, choose Cancel", do not count. In pointwise mode any invention caps the score below 5.

The judge may favor whichever reply sits in a given position, so pairwise judges every pair twice with the order swapped and averages the two verdicts; opposite verdicts become a tie. Paired score differences and win rates come with bootstrap 95% confidence intervals, and a difference whose interval crosses 0 is not treated as a result. Agreement between the judge and a human rater has not been measured yet.

Three rule-based metrics (`src/metrics.py`) run alongside the judge: a regex check for concrete values such as phone numbers, emails, URLs, amounts and order IDs, the placeholder rate, and the mean word count. They need no API calls and serve as a cross-check on the judge.

## Ablation (LoRA configuration)

Each run changes one LoRA setting relative to the SFT r16 baseline and keeps everything else fixed (alpha = 2r, seed 42). The test difference is the mean paired difference against r16 with its 95% confidence interval.

| Run | Trainable params | Peak memory per GPU (GB) | Training time (min) | Eval loss | Test score | Test difference |
|---|---|---|---|---|---|---|
| r4 | 8.26M | 10.59 | 104.5 | 0.575 | 6.33 | -0.15 [-0.39, 0.09] |
| r16 (baseline) | 33.03M | 10.99 | 97.6 | 0.555 | 6.48 | |
| r64 | 132.12M | 12.60 | 105.5 | 0.545 | 6.29 | -0.20 [-0.47, 0.07] |
| Attention only | 11.80M | 10.18 | 94.5 | 0.591 | 6.33 | -0.16 [-0.42, 0.10] |
| QLoRA | 33.03M | 5.22 | 111.4 | 0.560 | 6.65 | +0.17 [-0.14, 0.46] |

Generation quality does not differ significantly between runs: every interval crosses 0, and the problems found after SFT show up in every run, which points to the data rather than the LoRA configuration as the bottleneck. The runs differ mainly in cost. QLoRA halves memory at the price of 14% slower training, so r16 is the default and QLoRA is the fallback when memory is short. Each run used a single seed, so small differences are not reliable.

## Examples

All three examples use greedy decoding, and the pointwise judge score is in parentheses.

Question (test): I want to see when will my product arrive, help me

| Base (4) | SFT (9) | DPO (9) |
|---|---|---|
| Of course! To help you find out when your product will arrive, I’ll need a little more information:<br>- Your **order number** (if you have it)<br>- The **website** or store you purchased from (e.g., www.examplestore.com)<br>- The **delivery address** you provided at checkout<br>Once I have these details, I can guide you on how to check your estimated delivery date.<br>If you're still unsure, you can also check your order confirmation email or go to the "My Orders" section of the store’s website.<br>Let me know so I can assist further! 😊 | We understand your eagerness to track the progress of your product and know when it will arrive. To provide you with the most accurate information, could you please provide us with the {{Order Number}} or {{Tracking Number}}? With this information, we can check the status of your shipment and give you an estimated delivery date. Your patience is greatly appreciated as we work together to ensure a smooth delivery experience. | We understand your eagerness to track the delivery of your product. To provide you with an accurate estimate of its arrival, could you please provide us with the {{Order Number}} or {{Tracking Number}}? With this information, we will be able to give you the most up-to-date status and expected delivery date. |

The first example is a delivery question from the test set. The base model lists the details it needs, but makes up an example URL, `www.examplestore.com`, which the judge flags as invented. SFT asks for the order and tracking numbers with placeholders, but also carries over Bitext boilerplate such as the closing "Your patience is greatly appreciated". The DPO reply is almost the same as SFT's without that closing line, and the pairwise judge preferred it as more concise.

Question (ood): hey quick q - do you guys have a phone number i can call? chat bots never help

| Base (2) | SFT (8) | DPO (9) |
|---|---|---|
| Hi there! Thanks for reaching out — I totally understand that chatbots can sometimes feel a bit limited. While we do have a phone support line available, our team is currently working to improve access to live support.<br>For now, you can try calling us at: **{{Phone Number}}**<br>If you're having trouble finding the right number or need help with something specific, just let me know your order details (like {{Order Number}} or {{Date of Purchase}}), and I’ll guide you through the next steps.<br>We’re here to help — just give us a bit more info and we’ll get you sorted! 😊 | Thank you for reaching out! I completely understand your frustration with chatbots and your desire to speak with a human representative. Rest assured, we have a dedicated customer support team that is available to assist you. You can reach us at {{Customer Support Phone Number}}. Our team is trained to provide personalized assistance and will be more than happy to help you with any questions or concerns you may have. We value your time and are committed to ensuring your satisfaction. | Thank you for reaching out! I understand that you're looking for a phone number to call for assistance. While we value the convenience of chatbots, we also recognize that some customers prefer speaking directly with a human representative. To connect with one of our dedicated support agents, please call {{Customer Support Phone Number}}. They will be more than happy to assist you with any questions or concerns you may have. |

The second example is an out-of-distribution question asking for a phone number. The base model asserts that the store has phone support and adds that "our team is currently working to improve access to live support". Both are store-specific claims, and the judge flags them. SFT gives the number as `{{Customer Support Phone Number}}`, but the second half of the reply is pleasantries. DPO keeps the same structure with fewer pleasantries, but phrases like "dedicated support agents" remain, and the pairwise judge flagged both SFT and DPO for invented claims.

Question (test): I need to download the invoice #00108, how can I do it?

| Base (9) | SFT (4) | DPO (10) |
|---|---|---|
| To download invoice #00108, please follow these steps:<br>1. Log in to your account on our website.<br>2. Navigate to the "My Account" section.<br>3. Select "Orders" or "Invoices" from the menu.<br>4. Search for invoice #00108 using the invoice number field.<br>5. Once found, click on the invoice to view it.<br>6. Look for the "Download" or "Print" button and save the file to your device.<br>If you're still having trouble, please provide your {{Order Number}} or the date of the invoice, and we can assist further.<br>For additional help, you can also contact our support team at {{Support Phone Number}}. | I'm on it! I completely understand your need to download the invoice with the number #{{Invoice Number}}. To download your invoice, please follow these steps:<br>1. Log in to your account on our website.<br>2. Navigate to the "Billing" or "Invoices" section.<br>3. Look for the option to view or download your invoices.<br>4. Enter the invoice number #{{Invoice Number}} in the search bar or filter options.<br>5. Click on the download button or link next to the invoice.<br>6. The invoice will be downloaded to your device in PDF format.<br>If you encounter any difficulties or have further questions, please don't hesitate to let me know. I'm here to assist you every step of the way. | I understand your need to download the invoice with the number #{{Invoice Number}}. To download your invoice, please follow these steps:<br>1. Log in to your account on our website.<br>2. Navigate to the "Billing" or "Invoices" section.<br>3. Look for the option to view or download your invoices.<br>4. Enter the invoice number #{{Invoice Number}} in the search bar if available.<br>5. Click on the download button or link next to the invoice.<br>6. Save the invoice to your desired location on your device.<br>If you encounter any difficulties or have further questions, please don't hesitate to let me know. |

The third example is a failure. The customer already gave the invoice number #00108, and the base model used it and scored 9. SFT rewrote it as `#{{Invoice Number}}`: in Bitext the numbers in questions are themselves placeholders, so the model learned to turn every number into one. SFT did this on all 13 test questions that include a customer's own number. The judge took points off SFT for a different reason, the invented claim that the invoice downloads as a PDF, and did not notice the replaced number. The rubric catches values that should not have been written, but not values that should have been kept. DPO did not fix this either: it also replaces the number with a placeholder, and the pointwise judge gave it 10. Compared directly with the base model, the pairwise judge picked the base model in both orders, citing the replaced number. The cause is in the data. 85 questions in the preference split include a customer's number, and none of SFT's 340 samples for them kept it, so the preference pairs contain no correct reply to learn from.

## Problems during training

With the first version of the judge, pointwise rated SFT higher while pairwise had the base model winning 70% of the time, and 80 items had conflicting verdicts. The two modes used different standards: pointwise had an explicit rubric and invention rules, pairwise had one vague instruction. After both modes switched to the same rubric and invention definitions, the conflicts dropped to 24.

The judge runs with thinking enabled, and reasoning tokens count toward `max_tokens`. With a limit of 1000, many outputs were cut off during reasoning and could not be parsed. Raising the limit to 4000 fixed it.

Training on a T4 has to use fp16, since the T4 does not support bf16. Newer TRL versions leave the adapter parameters in bf16 or fp16, and the fp16 GradScaler cannot unscale those gradients, so training fails. Both the SFT and DPO scripts cast the trainable LoRA parameters to fp32 before training starts, and the DPO script now has the same `--dtype float16` option as the SFT script.

When building preference pairs, the plan was that if even the best sample had a flaw, the judge would make a minimal edit, replacing invented content with placeholders, and the edited reply would become the chosen one. A spot check showed that about 30% of the edits were not minimal: some replaced the whole answer with a single placeholder, others added new steps, and the judge still scored these edits highly. Training on them would teach the model to answer with a placeholder, so only pairs sampled from the model itself were kept.

Single judge scores also turned out to be noisier than expected. Rescoring 30 random pairs flipped or tied the preference in 7 of them. Most of the noise comes from invention calls on borderline cases, such as whether a UI button name counts as a store-specific capability. Because any invention caps the score below 5, one changed call moves a score by 5 to 7 points. By a rough estimate about 13% of the preference labels are reversed, so DPO training uses label smoothing (cDPO) to reduce the effect of the noise.

The first DPO run used a learning rate of 1e-5. Eval loss only went from the initial 0.693 to 0.678, the reward margin between chosen and rejected was 0.03, and the model barely changed. 1e-5 is a typical rate for full-parameter DPO, while LoRA needs a much larger one; SFT used 2e-4. With 5e-5, eval loss fell to 0.61 by the end of the first epoch and rose back to 0.64 in the second, a sign that the model had started memorizing the 1188 training pairs, so the final run trains for one epoch.

Building the preference data took 8987 judge calls and about 12.7 million tokens, at a cost of about 30 yuan. Most of it went to thinking output, and because the rubric sits in the second half of the prompt, the input almost never hit the cache.

## Limitations

The judge that scored the DPO preference pairs is also the judge used for the final evaluation. Part of any improvement DPO shows in that judge's eyes may come from learning the judge's taste. For the conclusions to hold, the evaluation should be repeated with a judge from a different provider, or with a blind human rating of part of the out-of-distribution set. The current results point the same way: DPO mainly improved the writing style the judge likes, plain-text invented rules did not go down, and pleasantries went up.

The training data is synthetic and template-based, so the replies have one style, and the model picked up the template's boilerplate along with it. Numbers in the synthetic questions are always placeholders, which is what caused the failure case above. DPO's preference pairs come from SFT's own samples, so anything SFT never writes, DPO cannot learn.

SFT cost 31 points on IFEval, and DPO did not bring them back. Keeping general ability would need general instruction data mixed into SFT, or fewer steps and a lower learning rate; none of these has been tried yet.

The training data and the in-distribution test set are all in English. The out-of-distribution set has only 15 French questions, too few for reliable cross-lingual conclusions. The ablation also used a single seed per run.

## Reproduction

```
support-llm/
  data/
    support/         # splits written by prepare_data.py
    prefs/           # DPO preference pairs
    ood_raw.jsonl    # hand-written out-of-distribution questions
  src/
    prepare_data.py  # data split
    metrics.py       # rule metrics: invented details, placeholders, length
    judge.py         # LLM judge client
    generate.py      # batch generation with vLLM
    eval_responses.py
    winrate.py
    train_sft.py
    merge_lora.py
    build_prefs.py
    train_dpo.py
    train_grpo.py    # optional
  results/           # generations and evaluation results
  tests/             # unit tests for judge.py (pytest, no API calls)
```

Python 3.10 or later is required. The local machine only processes data and calls the judge, so it does not need torch:

```bash
python3 -m venv .venv-local && source .venv-local/bin/activate
pip install -U datasets transformers openai numpy jinja2
```

On the GPU machine, training and inference use separate virtual environments so that vLLM and the training stack do not pull conflicting torch versions. Only `requirements-infer.txt` for the inference environment is committed so far; the training environment can be installed with the commands below and exported with `pip freeze`.

```bash
python -m venv .venv-train && source .venv-train/bin/activate
pip install -U torch transformers trl peft datasets accelerate bitsandbytes wandb openai

python -m venv .venv-infer && source .venv-infer/bin/activate
pip install -U vllm "lm-eval[ifeval]" datasets openai
```

The judge's endpoint, key and model name go in `.env` (`JUDGE_BASE_URL`, `JUDGE_API_KEY`, `JUDGE_MODEL`). The commands below assume two T4 GPUs. On a card with bf16 support, such as an A100, drop `--dtype float16` and replace `--dtype half` with `bfloat16`.

```bash
# data
python src/prepare_data.py

# SFT (training environment)
accelerate launch --num_processes 2 src/train_sft.py --run_name sft-r16 --grad_accum 1 --dtype float16
python src/merge_lora.py adapters/sft-r16 merged/sft-r16

# sampling and preference pairs (inference environment, then local)
python src/generate.py --adapter adapters/sft-r16 --split pref --n 4 --temperature 0.9 \
  --dtype half --tp 2 --out results/samples_pref.jsonl
python src/build_prefs.py --samples results/samples_pref.jsonl --revise --out data/prefs_all
# keep only pairs sampled from the model, drop the judge's edits
python -c "from datasets import load_from_disk; load_from_disk('data/prefs_all') \
.filter(lambda x: x['source'] == 'sampled').save_to_disk('data/prefs')"

# DPO (training environment)
accelerate launch --num_processes 2 src/train_dpo.py --run_name dpo-b0.1 \
  --dtype float16 --grad_accum 2 --label_smoothing 0.1 --lr 5e-5 --epochs 1

# evaluation: generate (inference environment), then call the judge (local)
python src/generate.py --model merged/sft-r16 --adapter adapters/dpo-b0.1 --split test \
  --dtype half --tp 2 --out results/gen_dpo_test.jsonl
python src/eval_responses.py --gen results/gen_dpo_test.jsonl --out results/eval_dpo_test.json
python src/winrate.py results/gen_dpo_test.jsonl results/gen_sft_test.jsonl
python src/winrate.py results/gen_dpo_test.jsonl results/gen_base_test.jsonl

# IFEval (use absolute paths for local models; a path that is not found is treated as a Hugging Face model name)
ARGS=dtype=half,tensor_parallel_size=2,gpu_memory_utilization=0.85,max_model_len=4096
lm_eval --model vllm --model_args pretrained=Qwen/Qwen3-4B-Instruct-2507,$ARGS \
  --tasks ifeval --apply_chat_template --batch_size auto --output_path results/lm_eval/base
lm_eval --model vllm --model_args pretrained=$PWD/merged/sft-r16,$ARGS \
  --tasks ifeval --apply_chat_template --batch_size auto --output_path results/lm_eval/sft
lm_eval --model vllm \
  --model_args pretrained=$PWD/merged/sft-r16,lora_local_path=$PWD/adapters/dpo-b0.1,max_lora_rank=64,$ARGS \
  --tasks ifeval --apply_chat_template --batch_size auto --output_path results/lm_eval/dpo

# serving: one base model with several LoRA adapters
vllm serve merged/sft-r16 --served-model-name support-sft \
  --enable-lora --max-lora-rank 64 \
  --lora-modules support-dpo=adapters/dpo-b0.1 --max-model-len 2048
```

Unit tests: `pytest tests`.
