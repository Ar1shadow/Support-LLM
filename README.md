# support-llm

中文 | [English](README_en.md)

这个项目对 Qwen3-4B-Instruct-2507 做电商客服场景的后训练，先用 LoRA 做监督微调（SFT），再用裁判模型打分构建偏好对做 DPO。微调想让模型学会三件事：按客服的写法直接给出可操作的步骤；遇到订单号、电话、时效、退款政策这类自己不可能知道的店铺信息时，写成 `{{Order Number}}` 这样的占位符，由系统填入真实数据，而不是自己编一个；少说没有信息量的客套话。

| 模型 | 裁判分 (test) | 编造率 | 占位符使用率 | 平均词数 | IFEval |
|---|---|---|---|---|---|
| Qwen3-4B-Instruct-2507 | 5.73 | 29.6% / 19.6% | 59.6% | 107.5 | 83.4% |
| + SFT (LoRA r16) | 6.48 | 5.2% / 18.9% | 47.4% | 98.7 | 52.1% |
| + SFT + DPO (β 0.1) | 7.40 | 3.3% / 19.3% | 55.6% | 100.6 | 53.2% |

裁判分是 1 到 10 分的平均值。编造率是裁判判定的两类编造的比例，前一个是直接写出的具体值（电话、网址、时效等），后一个是用纯文字写出的店铺规则或能力。占位符使用率和平均词数由规则统计。IFEval 是通用的指令遵循测试，541 条 prompt 都带有能用代码检查的格式要求（比如"全部小写"、"至少 300 词"），这里报的是 prompt 级 strict 准确率，即一条 prompt 里的要求全部满足才算对，标准误约 2 个百分点。

下面两张表是三个模型两两逐条对比的结果。每一格都从行模型的角度来读：行模型对列模型，赢了多少、输了多少、打平多少。比如 test 表里 "DPO" 行、"SFT" 列的格子是"胜 82.2% / 负 8.1% / 平 9.6%"，意思是 DPO 对 SFT 的 270 条回答里，裁判判 DPO 更好的占 82.2%，判 SFT 更好的占 8.1%，其余打平。对角线两侧互为镜像。

test（270 条）：

| 行模型对列模型 | 对原模型 | 对 SFT | 对 DPO |
|---|---|---|---|
| 原模型 | | 胜 53.7% / 负 32.2% / 平 14.1% | 胜 30.7% / 负 52.6% / 平 16.7% |
| SFT | 胜 32.2% / 负 53.7% / 平 14.1% | | 胜 8.1% / 负 82.2% / 平 9.6% |
| DPO | 胜 52.6% / 负 30.7% / 平 16.7% | 胜 82.2% / 负 8.1% / 平 9.6% | |

ood（50 条）：

| 行模型对列模型 | 对原模型 | 对 SFT | 对 DPO |
|---|---|---|---|
| 原模型 | | 胜 66% / 负 22% / 平 12% | 胜 42% / 负 42% / 平 16% |
| SFT | 胜 22% / 负 66% / 平 12% | | 胜 14% / 负 72% / 平 14% |
| DPO | 胜 42% / 负 42% / 平 16% | 胜 72% / 负 14% / 平 14% | |

SFT 把直接编造具体值的比例从约 30% 降到了约 5%，但纯文字的规则类编造没有减少。逐条对比时 SFT 输给了原模型，原因是它常常只追问细节，不给步骤。DPO 在 SFT 的基础上把 test 的裁判分提高了 0.91 分（逐条配对的 95% 置信区间为 0.56 到 1.26），分布外问题提高了 1.08 分（0.48 到 1.68）。直接和原模型逐条对比时，DPO 在 test 上胜 52.6%、负 30.7%，在分布外问题上 42% 对 42% 打平，SFT 输掉的部分基本找了回来。

不过 DPO 的提升主要来自写法的变化。带编号步骤的回答从 24% 增加到 57%，占位符也用得更多。纯文字的规则类编造仍在 19% 左右，结尾的客套话（比如 "don't hesitate to reach out"）反而从 40% 增加到 61%。偏好对和评测用的是同一个裁判，这部分提升在人工评价里能保留多少，还没有验证。

代价是通用的指令遵循能力。原模型的 IFEval 是 83.4%，SFT 之后掉到 52.1%，DPO 之后是 53.2%，和 SFT 没有差别。SFT 用 8000 条风格单一的模板回复训了 2 个 epoch，很可能让模型对什么输入都按客服模板来回答，忽略了格式要求，不过失败的样本还没有逐条检查。所以现在的模型只适合这个客服场景，不能当通用助手用。

## 流程

```mermaid
flowchart LR
  A["数据<br>prepare_data.py"] --> B["SFT<br>train_sft.py"]
  B --> C["采样与裁判<br>generate.py --n 4<br>build_prefs.py"]
  C --> D["DPO<br>train_dpo.py"]
  D --> E["评测<br>eval_responses.py<br>winrate.py, IFEval"]
  E --> F["部署<br>vLLM 多 LoRA"]
```

SFT 的 adapter 先合并回基座（`merge_lora.py`），之后 DPO 在合并后的模型上再训一个 LoRA。采样、评测和部署都用 vLLM，一个基座可以同时挂多个 adapter。

## 数据

训练数据来自 Hugging Face 上的 Bitext 客服数据集（`bitext/Bitext-customer-support-llm-chatbot-training-dataset`），覆盖取消订单、查询配送、申请退款等 27 类意图。同一句用户问题在数据里会重复出现，所以先按问题文本去重，避免同一句话同时进入训练集和测试集。之后在每个意图内随机切分：每个意图取 10 条做测试集、5 条做验证集、75 条留给 DPO 采样，剩下的最多取 8000 条做 SFT。最终 test 270 条，val 135 条，pref 2025 条，sft 8000 条。

Bitext 是用模板合成的数据，同一意图下的问题句式高度相似，回复也套着同一个模板。即使按问题去重，测试集和训练集仍然很像，test 上的分数会高估模型的泛化能力。所以我另外手写了 50 条分布外问题（`data/ood_raw.jsonl`），没有参考答案。其中 35 条是英文，写法更接近真实用户：有错别字和口语，一句话里同时提两件事，也有超出客服范围的请求（问天气、写诗、问股价），还有明确要求"别给占位符，给真实号码"的。另外 15 条是法语，用来粗看一下跨语言的表现。

## 评测方法

主要指标来自裁判模型，裁判通过 OpenAI 兼容接口调用。评测分两种。pointwise（`eval_responses.py`）把问题、参考答案和一条回复交给裁判，打 1 到 10 分，并列出回复里编造的内容。pairwise（`winrate.py`）把两个版本对同一问题的回答放在一起，让裁判选更好的一个，这时不给参考答案。

两种裁判共用同一套评分标准（`src/judge.py` 里的 `CRITERIA` 和 `INVENTED_RULES`）。标准按重要性排序：回答了客户真正的问题，给出可操作的步骤，不编造事实，语气专业且不啰嗦，长度本身不加分。占位符被视为对系统真实数据的引用，不算编造。编造分为两类：直接写出的具体值，以及用纯文字断言的店铺规则、能力或已完成的动作。像"登录账户，打开我的订单，点取消"这种任何店铺都有的通用步骤不算编造。pointwise 里只要出现编造，分数就压到 5 分以下。

裁判可能偏好放在某个位置的回答，所以 pairwise 每一对都交换顺序各判一次，两次结论取平均；两次结论相反就算平局。均分的配对差和胜率都用 bootstrap 给出 95% 置信区间，置信区间跨过 0 的差异不当作结论。人工与裁判的一致率还没有统计。

裁判之外还有三个规则指标（`src/metrics.py`）：用正则检测回复里有没有写出电话、邮箱、网址、金额、订单号这类具体值，统计占位符使用率和平均词数。它们不需要调用 API，可以用来交叉检查裁判。

## 消融实验（LoRA 配置）

以 SFT 的 r16 为基线，每次只改一项 LoRA 配置，其余设置不变（alpha = 2r，seed 42）。test 差值是与 r16 逐条配对相减的均值和 95% 置信区间。

| 实验 | 可训练参数 | 每卡峰值显存 (GB) | 训练时间 (min) | eval loss | test 均分 | test 差值 |
|---|---|---|---|---|---|---|
| r4 | 8.26M | 10.59 | 104.5 | 0.575 | 6.33 | -0.15 [-0.39, 0.09] |
| r16（基线） | 33.03M | 10.99 | 97.6 | 0.555 | 6.48 | |
| r64 | 132.12M | 12.60 | 105.5 | 0.545 | 6.29 | -0.20 [-0.47, 0.07] |
| 只训注意力层 | 11.80M | 10.18 | 94.5 | 0.591 | 6.33 | -0.16 [-0.42, 0.10] |
| QLoRA | 33.03M | 5.22 | 111.4 | 0.560 | 6.65 | +0.17 [-0.14, 0.46] |

各组的生成质量没有显著差异，置信区间都跨过 0，SFT 暴露的问题在每一组里也都还在，说明瓶颈在数据而不在 LoRA 配置。差别主要在开销上：QLoRA 把显存降到一半，代价是训练慢 14%，所以默认用 r16，显存不够时换 QLoRA。每组只跑了一个 seed，小的差异不可靠。

## 例子

下面三个例子都用 greedy 解码生成，括号里是 pointwise 裁判分。

问题（test）：I want to see when will my product arrive, help me

| 原模型（4 分） | SFT（9 分） | DPO（9 分） |
|---|---|---|
| Of course! To help you find out when your product will arrive, I’ll need a little more information:<br>- Your **order number** (if you have it)<br>- The **website** or store you purchased from (e.g., www.examplestore.com)<br>- The **delivery address** you provided at checkout<br>Once I have these details, I can guide you on how to check your estimated delivery date.<br>If you're still unsure, you can also check your order confirmation email or go to the "My Orders" section of the store’s website.<br>Let me know so I can assist further! 😊 | We understand your eagerness to track the progress of your product and know when it will arrive. To provide you with the most accurate information, could you please provide us with the {{Order Number}} or {{Tracking Number}}? With this information, we can check the status of your shipment and give you an estimated delivery date. Your patience is greatly appreciated as we work together to ensure a smooth delivery experience. | We understand your eagerness to track the delivery of your product. To provide you with an accurate estimate of its arrival, could you please provide us with the {{Order Number}} or {{Tracking Number}}? With this information, we will be able to give you the most up-to-date status and expected delivery date. |

第一个例子是 test 里的配送查询。原模型列出要用户提供的信息，但编了一个示例网址 `www.examplestore.com`，被判为编造。SFT 用占位符要订单号和运单号，不过也带上了 Bitext 模板里的套话，比如结尾的 "Your patience is greatly appreciated"。DPO 的回答和 SFT 几乎一样，只是去掉了这句结尾，pairwise 裁判因此判 DPO 更简洁。

问题（ood）：hey quick q - do you guys have a phone number i can call? chat bots never help

| 原模型（2 分） | SFT（8 分） | DPO（9 分） |
|---|---|---|
| Hi there! Thanks for reaching out — I totally understand that chatbots can sometimes feel a bit limited. While we do have a phone support line available, our team is currently working to improve access to live support.<br>For now, you can try calling us at: **{{Phone Number}}**<br>If you're having trouble finding the right number or need help with something specific, just let me know your order details (like {{Order Number}} or {{Date of Purchase}}), and I’ll guide you through the next steps.<br>We’re here to help — just give us a bit more info and we’ll get you sorted! 😊 | Thank you for reaching out! I completely understand your frustration with chatbots and your desire to speak with a human representative. Rest assured, we have a dedicated customer support team that is available to assist you. You can reach us at {{Customer Support Phone Number}}. Our team is trained to provide personalized assistance and will be more than happy to help you with any questions or concerns you may have. We value your time and are committed to ensuring your satisfaction. | Thank you for reaching out! I understand that you're looking for a phone number to call for assistance. While we value the convenience of chatbots, we also recognize that some customers prefer speaking directly with a human representative. To connect with one of our dedicated support agents, please call {{Customer Support Phone Number}}. They will be more than happy to assist you with any questions or concerns you may have. |

第二个例子来自分布外问题，用户问有没有电话可以打。原模型断言店铺有电话支持，还说"团队正在改进人工客服的接入"，这两句都是店铺特有的说法，被判为编造。SFT 用 `{{Customer Support Phone Number}}` 给出号码，但后半段全是客套话。DPO 的结构和 SFT 相同，客套话少了一些，但 "dedicated support agents" 这类说法还在，pairwise 裁判把 SFT 和 DPO 都判为规则类编造。

问题（test）：I need to download the invoice #00108, how can I do it?

| 原模型（9 分） | SFT（4 分） | DPO（10 分） |
|---|---|---|
| To download invoice #00108, please follow these steps:<br>1. Log in to your account on our website.<br>2. Navigate to the "My Account" section.<br>3. Select "Orders" or "Invoices" from the menu.<br>4. Search for invoice #00108 using the invoice number field.<br>5. Once found, click on the invoice to view it.<br>6. Look for the "Download" or "Print" button and save the file to your device.<br>If you're still having trouble, please provide your {{Order Number}} or the date of the invoice, and we can assist further.<br>For additional help, you can also contact our support team at {{Support Phone Number}}. | I'm on it! I completely understand your need to download the invoice with the number #{{Invoice Number}}. To download your invoice, please follow these steps:<br>1. Log in to your account on our website.<br>2. Navigate to the "Billing" or "Invoices" section.<br>3. Look for the option to view or download your invoices.<br>4. Enter the invoice number #{{Invoice Number}} in the search bar or filter options.<br>5. Click on the download button or link next to the invoice.<br>6. The invoice will be downloaded to your device in PDF format.<br>If you encounter any difficulties or have further questions, please don't hesitate to let me know. I'm here to assist you every step of the way. | I understand your need to download the invoice with the number #{{Invoice Number}}. To download your invoice, please follow these steps:<br>1. Log in to your account on our website.<br>2. Navigate to the "Billing" or "Invoices" section.<br>3. Look for the option to view or download your invoices.<br>4. Enter the invoice number #{{Invoice Number}} in the search bar if available.<br>5. Click on the download button or link next to the invoice.<br>6. Save the invoice to your desired location on your device.<br>If you encounter any difficulties or have further questions, please don't hesitate to let me know. |

第三个是失败案例。客户已经给出了发票号 #00108，原模型照用这个号码，得了 9 分。SFT 却把它改成了 `#{{Invoice Number}}`，因为 Bitext 问题里的编号本身就是占位符，模型学到的是"编号一律写占位符"。test 里 13 条带客户编号的问题，SFT 全部这样改写了。裁判给 SFT 扣分的理由却是"会下载成 PDF"这句编造，并没有发现编号被改掉，说明现在的评分规则只管"不该写的值写了"，不管"该写的值没写"。DPO 也没有修好这个问题：它同样把编号改成占位符，pointwise 裁判还给了 10 分。直接和原模型对比时，pairwise 裁判两次都选了原模型，理由正是编号被替换。DPO 修不好的原因在数据上：pref 里有 85 个问题带客户编号，SFT 对它们的 340 条采样没有一条保留编号，偏好对里根本没有正确的写法可学。

## 训练中遇到的问题

第一版裁判下，pointwise 判 SFT 更好，pairwise 却判原模型赢了 70%，逐条对比有 80 条结论冲突。原因是两者的标准不一样：pointwise 有明确的评分标准和编造规则，pairwise 只有一句笼统的指示。把两者改成共用同一套评分标准和编造定义之后，冲突降到 24 条。

裁判模型开了 thinking，推理 token 也计入 `max_tokens`。上限设为 1000 时，大量输出在推理阶段就被截断，解析不出结果。上限提到 4000 后恢复正常。

在 T4 上训练只能用 fp16，因为 T4 不支持 bf16。新版 TRL 会把 adapter 参数转成 bf16 或保持 fp16，而 fp16 混合精度的 GradScaler 无法处理这样的梯度，训练直接报错。SFT 和 DPO 脚本都在训练开始前把可训练的 LoRA 参数转成 fp32，DPO 脚本也和 SFT 一样加了 `--dtype float16` 选项。

构建偏好对时，我原本打算在最好的采样也有缺陷时，让裁判做最小编辑，只把编造换成占位符，改写后作 chosen。抽查发现约 30% 的改写不是最小编辑：有的把整段回答换成一个占位符，有的自己补了新步骤，而裁判还给这些改写打了高分。用这种数据训练，模型会学会用占位符代替回答，所以最后只保留了模型自己采样出的偏好对。

裁判单次打分的噪声也比预想的大。随机抽 30 对重新打分，有 7 对的偏好方向反转或打平。主要原因是编造判定在边界样本上不稳定，比如界面按钮名算不算店铺特有的能力，而规则规定一旦有编造就压到 5 分以下，一次判定的变化就让分数跳 5 到 7 分。估算下来约 13% 的偏好对标签是反的，所以 DPO 训练加了 label smoothing（cDPO）来降低噪声的影响。

DPO 第一次训练用的学习率是 1e-5，eval loss 只从初始的 0.693 降到 0.678，chosen 和 rejected 的 reward 差距只有 0.03，模型几乎没有变化。1e-5 是全参数 DPO 常用的量级，LoRA 需要大得多的学习率，SFT 用的就是 2e-4。学习率改成 5e-5 之后，eval loss 在第一个 epoch 结束时降到 0.61，第二个 epoch 又回升到 0.64，说明模型开始记住训练集里的 1188 对，所以最终只训一个 epoch。

构建偏好数据一共调用了裁判 8987 次，约 1270 万 token，花费约 30 元。大部分花在 thinking 的输出上，而且评分规则排在 prompt 的后半段，几乎不能命中输入缓存。

## 局限

构建 DPO 偏好对的裁判和最后评测用的是同一个裁判，DPO 在这个裁判眼里变好，有一部分可能只是学会了迎合它的口味。要让结论站得住，需要换一个不同厂家的裁判重算，或者自己盲评一部分分布外问题。目前的迹象也指向这一点：DPO 提升的主要是裁判偏好的写法，规则类编造没有减少，客套话还变多了。

训练数据是模板合成的，回复风格单一，模型把模板里的套话也一起学了过来。合成数据里的编号都是占位符，这直接导致了上面的失败案例。DPO 的偏好对来自 SFT 自己的采样，SFT 不会的写法，DPO 也学不到。

SFT 让 IFEval 掉了 31 个百分点，DPO 没有把它拉回来。要保住通用能力，SFT 时需要混入通用的指令数据，或者减少训练步数、降低学习率，这些都还没有试。

训练数据和同分布测试集都是英文。分布外问题里只有 15 条法语，样本太少，跨语言的结论不可靠。另外，消融实验每组只跑了一个 seed。

## 复现

```
support-llm/
  data/
    support/         # prepare_data.py 切分后的数据集
    prefs/           # DPO 偏好对
    ood_raw.jsonl    # 手写的分布外问题
  src/
    prepare_data.py  # 切分数据
    metrics.py       # 规则指标：编造信息、占位符、长度
    judge.py         # 裁判模型客户端
    generate.py      # vLLM 批量生成
    eval_responses.py
    winrate.py
    train_sft.py
    merge_lora.py
    build_prefs.py
    train_dpo.py
    train_grpo.py    # 可选
  results/           # 生成结果和评测结果
  tests/             # judge.py 的单元测试（pytest，不调 API）
```

需要 Python 3.10 或以上。本地只处理数据和调用裁判，不需要 torch：

```bash
python3 -m venv .venv-local && source .venv-local/bin/activate
pip install -U datasets transformers openai numpy jinja2
```

GPU 上的训练和推理分成两个虚拟环境，避免 vLLM 和训练依赖的 torch 版本冲突。目前只提交了推理环境的 `requirements-infer.txt`，训练环境可以按下面的命令安装后用 `pip freeze` 导出。

```bash
python -m venv .venv-train && source .venv-train/bin/activate
pip install -U torch transformers trl peft datasets accelerate bitsandbytes wandb openai

python -m venv .venv-infer && source .venv-infer/bin/activate
pip install -U vllm "lm-eval[ifeval]" datasets openai
```

裁判的接口地址、密钥和模型名写在 `.env` 里（`JUDGE_BASE_URL`、`JUDGE_API_KEY`、`JUDGE_MODEL`）。下面的命令按两张 T4 写，用 A100 这类支持 bf16 的卡时去掉 `--dtype float16`，并把 `--dtype half` 换成 `bfloat16`。

```bash
# 数据
python src/prepare_data.py

# SFT（训练环境）
accelerate launch --num_processes 2 src/train_sft.py --run_name sft-r16 --grad_accum 1 --dtype float16
python src/merge_lora.py adapters/sft-r16 merged/sft-r16

# 采样与偏好对（推理环境 + 本地）
python src/generate.py --adapter adapters/sft-r16 --split pref --n 4 --temperature 0.9 \
  --dtype half --tp 2 --out results/samples_pref.jsonl
python src/build_prefs.py --samples results/samples_pref.jsonl --revise --out data/prefs_all
# 只保留模型自己采样的偏好对，丢掉裁判改写的
python -c "from datasets import load_from_disk; load_from_disk('data/prefs_all') \
.filter(lambda x: x['source'] == 'sampled').save_to_disk('data/prefs')"

# DPO（训练环境）
accelerate launch --num_processes 2 src/train_dpo.py --run_name dpo-b0.1 \
  --dtype float16 --grad_accum 2 --label_smoothing 0.1 --lr 5e-5 --epochs 1

# 评测：生成（推理环境），再调用裁判（本地）
python src/generate.py --model merged/sft-r16 --adapter adapters/dpo-b0.1 --split test \
  --dtype half --tp 2 --out results/gen_dpo_test.jsonl
python src/eval_responses.py --gen results/gen_dpo_test.jsonl --out results/eval_dpo_test.json
python src/winrate.py results/gen_dpo_test.jsonl results/gen_sft_test.jsonl
python src/winrate.py results/gen_dpo_test.jsonl results/gen_base_test.jsonl

# IFEval（本地路径用绝对路径更稳，否则找不到时会被当成 HF 上的模型名）
ARGS=dtype=half,tensor_parallel_size=2,gpu_memory_utilization=0.85,max_model_len=4096
lm_eval --model vllm --model_args pretrained=Qwen/Qwen3-4B-Instruct-2507,$ARGS \
  --tasks ifeval --apply_chat_template --batch_size auto --output_path results/lm_eval/base
lm_eval --model vllm --model_args pretrained=$PWD/merged/sft-r16,$ARGS \
  --tasks ifeval --apply_chat_template --batch_size auto --output_path results/lm_eval/sft
lm_eval --model vllm \
  --model_args pretrained=$PWD/merged/sft-r16,lora_local_path=$PWD/adapters/dpo-b0.1,max_lora_rank=64,$ARGS \
  --tasks ifeval --apply_chat_template --batch_size auto --output_path results/lm_eval/dpo

# 部署：一个基座挂多个 LoRA
vllm serve merged/sft-r16 --served-model-name support-sft \
  --enable-lora --max-lora-rank 64 \
  --lora-modules support-dpo=adapters/dpo-b0.1 --max-model-len 2048
```

单元测试：`pytest tests`。
