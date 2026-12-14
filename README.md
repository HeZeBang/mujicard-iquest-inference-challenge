# IQuest-Q1 inference challenge - solution archive

> Team MujiCard: @HeZeBang, @negativegluon, @BoNing-Gu

4.3x more math problems solved in 600s — achieved in just 8 hours on 8×H200! 🚀

At the Ubiquant × IQuest LLM Performance Optimization Challenge Finals, our team **MujiCard** took **1st place** by pushing **IQuest-Q1 (320B MoE)** from a 355-problem baseline to **1,526 / 2,197 solved** (finishing the full set in 570s) under strict constraints: a single 8×H200 node, 1 MB total submission size, no external weights, and max concurrency of 2.

Since the score scales with `(Throughput / Output Length) × Accuracy`, we attacked both fronts simultaneously:

🔹 **In-Think Self-Distillation:** We selected 800 curated math reasoning trajectories to perform CE+KL self-distillation on the base model, completing within 5 minutes. These problems underwent difficulty-stratified filtering, and for each trajectory, we kept only the answer portion outside the CoT, followed by rule-based processing and quality scoring with an external model to remove the model's self-debate and self-doubt, ensuring accurate and concise reasoning. By placing the output from outside the CoT back inside the CoT to train LoRA, we significantly compressed the model's CoT length from ~1500 to ~350 tok.

🔹 **2×TP4 Inference Engine:** Based on our thorough research into IQuestRT, as well as our experience in optimizing operators for the Hopper architecture during the preliminary round, we combined W4A8 MoE + FP8 Sink Attention, and NVLS multicast replacing NCCL with fused Residual + RMSNorm + FP8 quant, and splitted by NUMA into two independent TP=4 instances. Our final TPOT reaches ~1500 tok/s!

🔹 **Agent Swarm + GPU scheduler**: Another interesting aspect is our agent orchestration: we implemented an announcement-based collaboration flow, which ensures effective, timely communication and code integration among agents. In parallel, we implemented a lightweight GPU scheduler to intelligently queue and dispatch tasks across eight GPUs, thereby maximizing their utilization. These efforts have significantly boosted our iteration efficiency.

Huge thanks again to my teammates and UbiQuant for an unforgettable AI Infra sprint!

📖 Full document: https://negativegluon.github.io/posts/jiukun-finals/

👉 Source code: https://github.com/HeZeBang/mujicard-iquest-inference-challenge
